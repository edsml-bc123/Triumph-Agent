"""构建 150 题 7:3 双栖混合数据集（105 BigCodeBench-Instruct + 45 SWE-smith oauthlib）。

严格执行三道准入与防作弊红线：
1. BigCodeBench：libs 白名单过滤 + AST 保留 setUp/tearDown 拆出第 1 个 test_* 为 test_smoke.py +
   canonical_solution 在隔离临时目录跑 python -m pytest 100% 全绿才准入。
2. SWE-smith：过滤清晰 problem_statement (len>=60) 且修改文件 <=2 + 无 .git 快照拷贝 +
   实例级 PYTHONPATH 隔离 + 断言 pkg.__file__ 在临时沙箱内 + 双态准入（健康态必过、故障态必挂、
   回归抽检 PASS_TO_PASS 必过）。
3. 严格分层切分 100 Train (70 BCB + 30 SWE) / 50 Val (35 BCB + 15 SWE)，写出 manifest.json。
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.metadata
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

try:
    from .schema import EvalTask
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from schema import EvalTask


DATASETS_DIR = Path(__file__).resolve().parent
REPOS_DIR = DATASETS_DIR / "repos"

# 允许的第三方库导入名（标准库自动放行）
ALLOWED_THIRD_PARTY_LIBS = {
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "PIL",
    "requests",
    "bs4",
    "lxml",
    "dateutil",
    "pytz",
    "faker",
    "yaml",
}

# 明确禁止的库（GUI / 重型 DL / 系统二进制 / 服务进程 / 需公网）
FORBIDDEN_LIBS = {
    "tkinter",
    "torch",
    "tensorflow",
    "keras",
    "cv2",
    "django",
    "flask",
    "fastapi",
    "selenium",
    "playwright",
    "pyaudio",
    "pygame",
    "soundfile",
    "librosa",
    "ffmpeg",
    "pytesseract",
    "pyspark",
    "boto3",
    "paramiko",
    "smtplib",
    "imaplib",
    "ftplib",
    "psycopg2",
    "pymongo",
    "redis",
    "cryptography",
    "docx",
    "openpyxl",
    "pptx",
    "fitz",
    "pypdf",
    "PyPDF2",
    "wordcloud",
    "geopandas",
    "shapely",
    "folium",
    "networkx",
    "nltk",
    "spacy",
    "gensim",
    "transformers",
    "statsmodels",
    "xgboost",
    "lightgbm",
    "sympy",
    "tabulate",
    "chardet",
    "python-magic",
    "magic",
    "dnspython",
    "dns",
    "psutil",
    "pyautogui",
    "pynput",
    "winreg",
    "msvcrt",
    "winsound",
}

# 常见包名 -> 顶层导入名归一化
LIB_ALIAS_MAP = {
    "scikit-learn": "sklearn",
    "pillow": "PIL",
    "beautifulsoup4": "bs4",
    "python-dateutil": "dateutil",
    "pyyaml": "yaml",
    "opencv-python": "cv2",
    "Faker": "faker",
}

ALLOWED_ROOT_MODULES = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY_LIBS

# 疑似需要公网访问或交互式图形界面的特征词（从 prompt/code 做保守剔除）
NETWORK_HINT_RE = re.compile(
    r"\b(http://|https://|urlopen|requests\.get\(['\"]http|requests\.post\(['\"]http|smtplib\.SMTP|ftplib\.FTP|socket\.create_connection)\b"
)


def parse_py_list(val: Any) -> list[str]:
    """解析 JSON 数组或 Python 单引号 list 字符串（如 \"['random', 'itertools']\"）。"""
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return []


def normalize_lib(name: str) -> str:
    raw = name.strip()
    mapped = LIB_ALIAS_MAP.get(raw, LIB_ALIAS_MAP.get(raw.lower(), raw))
    return mapped.split(".")[0]


def is_bcb_libs_allowed(libs: list[str], code_prompt: str, canonical_solution: str) -> tuple[bool, str]:
    normalized = [normalize_lib(x) for x in libs if x and x.strip()]
    for lib in normalized:
        if lib in FORBIDDEN_LIBS or lib.lower() in FORBIDDEN_LIBS:
            return False, f"forbidden_lib:{lib}"
        if lib not in ALLOWED_ROOT_MODULES:
            return False, f"unlisted_lib:{lib}"
    combined = f"{code_prompt}\n{canonical_solution}"
    if NETWORK_HINT_RE.search(combined):
        return False, "network_hint"
    # 避免把依赖 matplotlib/tkinter 交互弹窗或绝对系统路径的题放进来
    if "plt.show(" in combined:
        return False, "interactive_plot"
    return True, "ok"


def _ensure_solution_import(code: str, entry_point: str) -> str:
    """若测试代码未导入 solution，则在顶部注入 from solution import *。"""
    if "from solution import" in code or "import solution" in code:
        return code
    return f"from solution import *\n{code}"


def split_unittest_smoke(test_code: str, entry_point: str) -> tuple[str, str, int] | None:
    """使用 AST 解析 unittest.TestCase，拆出第 1 个 test_* 为 smoke_test。

    保留全部 imports、模块级辅助定义、类级 setUp/tearDown/setUpClass/tearDownClass 及非 test_ 辅助方法。
    若总 test_* 方法数 < 2，则返回 None（确保 hidden_test 至少有 1 个独立用例）。
    """
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return None

    testcase_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(item, ast.FunctionDef) and item.name.startswith("test_") for item in node.body)
    ]
    if not testcase_classes:
        return None

    # 收集所有 (class_idx, method_name) 坐标
    all_tests: list[tuple[int, str]] = []
    for cls in testcase_classes:
        for item in cls.body:
            if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                all_tests.append((tree.body.index(cls), item.name))

    if len(all_tests) < 2:
        return None

    smoke_target = all_tests[0]
    smoke_tree = copy.deepcopy(tree)
    hidden_tree = copy.deepcopy(tree)

    for top_idx, (smoke_node, hidden_node) in enumerate(zip(smoke_tree.body, hidden_tree.body)):
        if not isinstance(smoke_node, ast.ClassDef):
            continue
        new_smoke_body = []
        new_hidden_body = []
        for s_item, h_item in zip(smoke_node.body, hidden_node.body):
            if isinstance(s_item, ast.FunctionDef) and s_item.name.startswith("test_"):
                if (top_idx, s_item.name) == smoke_target:
                    new_smoke_body.append(s_item)
                else:
                    new_hidden_body.append(h_item)
            else:
                # setUp / tearDown / setUpClass / tearDownClass / 辅助方法两边都完整保留
                new_smoke_body.append(s_item)
                new_hidden_body.append(h_item)

        smoke_node.body = new_smoke_body
        hidden_node.body = new_hidden_body

    # 清理不包含任何 test_* 方法的空测试类
    def _keep_node(node: ast.stmt) -> bool:
        if isinstance(node, ast.ClassDef) and any(
            isinstance(orig, ast.ClassDef) and orig.name == node.name for orig in testcase_classes
        ):
            return any(isinstance(x, ast.FunctionDef) and x.name.startswith("test_") for x in node.body)
        return True

    smoke_tree.body = [n for n in smoke_tree.body if _keep_node(n)]
    hidden_tree.body = [n for n in hidden_tree.body if _keep_node(n)]

    try:
        smoke_code = _ensure_solution_import(ast.unparse(smoke_tree), entry_point)
        hidden_code = _ensure_solution_import(ast.unparse(hidden_tree), entry_point)
    except Exception:
        return None

    return smoke_code, hidden_code, len(all_tests)


def verify_bcb_canonical(
    code_prompt: str,
    canonical_solution: str,
    smoke_test: str,
    hidden_test: str,
    timeout: int = 15,
) -> tuple[bool, float, str]:
    """用黄金答案在隔离临时目录运行 test_smoke.py + test_hidden.py。"""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="bcb_admit_") as tmp:
        tmp_path = Path(tmp)
        sol_code = f"{code_prompt.rstrip()}\n{canonical_solution}\n"
        (tmp_path / "solution.py").write_text(sol_code, encoding="utf-8")
        (tmp_path / "test_smoke.py").write_text(smoke_test, encoding="utf-8")
        (tmp_path / "test_hidden.py").write_text(hidden_test, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(tmp_path)
        env["MPLBACKEND"] = "Agg"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--no-header", "test_smoke.py", "test_hidden.py"],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, time.monotonic() - t0, "timeout"
        elapsed = time.monotonic() - t0
        if proc.returncode == 0:
            return True, elapsed, "ok"
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-1:] or ["pytest_failed"]
        return False, elapsed, f"pytest_fail:{tail[0][:120]}"


def build_bigcodebench_subset(
    total: int,
    hard_ratio: float,
    seed: int,
) -> tuple[list[EvalTask], dict[str, Any]]:
    rng = random.Random(seed)
    bcb_full = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    bcb_hard = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    hard_ids = {row["task_id"] for row in bcb_hard}

    target_hard = round(total * hard_ratio)
    target_full = total - target_hard

    rows_hard = [r for r in bcb_full if r["task_id"] in hard_ids]
    rows_full = [r for r in bcb_full if r["task_id"] not in hard_ids]
    rng.shuffle(rows_hard)
    rng.shuffle(rows_full)

    stats: Counter[str] = Counter()

    def _collect(candidates: list[dict[str, Any]], quota: int, difficulty: str) -> list[EvalTask]:
        picked: list[EvalTask] = []
        for row in candidates:
            if len(picked) >= quota:
                break
            stats[f"{difficulty}_scanned"] += 1
            libs = parse_py_list(row.get("libs"))
            code_prompt = row.get("code_prompt") or ""
            canonical = row.get("canonical_solution") or ""
            ok, reason = is_bcb_libs_allowed(libs, code_prompt, canonical)
            if not ok:
                stats[f"{difficulty}_skip_{reason.split(':')[0]}"] += 1
                continue

            split_res = split_unittest_smoke(row.get("test") or "", row.get("entry_point") or "task_func")
            if split_res is None:
                stats[f"{difficulty}_skip_ast_split"] += 1
                continue
            smoke_test, hidden_test, num_tests = split_res

            passed, elapsed, verify_msg = verify_bcb_canonical(
                code_prompt, canonical, smoke_test, hidden_test
            )
            if not passed:
                stats[f"{difficulty}_skip_{verify_msg.split(':')[0]}"] += 1
                continue

            stats[f"{difficulty}_admitted"] += 1
            picked.append(
                EvalTask(
                    task_id=row["task_id"],
                    source="bigcodebench",
                    split="train",  # 后续统一分层覆写
                    difficulty=difficulty,
                    prompt=(row.get("instruct_prompt") or row.get("complete_prompt") or "").strip(),
                    max_steps=10,
                    tags=[normalize_lib(x) for x in libs],
                    entry_point=row["entry_point"],
                    code_prompt=code_prompt,
                    smoke_test=smoke_test,
                    hidden_test=hidden_test,
                    libs=[normalize_lib(x) for x in libs],
                    metadata={
                        "dataset_split": "v0.1.4",
                        "num_total_tests": num_tests,
                        "num_smoke_tests": 1,
                        "num_hidden_tests": num_tests - 1,
                        "canonical_verify_sec": round(elapsed, 3),
                    },
                )
            )
            if len(picked) % 10 == 0 or len(picked) == quota:
                print(f"[BCB-{difficulty}] admitted {len(picked)}/{quota} (scanned {stats[f'{difficulty}_scanned']})")
        return picked

    hard_tasks = _collect(rows_hard, target_hard, "hard")
    full_tasks = _collect(rows_full, target_full, "full")

    if len(hard_tasks) < target_hard:
        print(f"[BCB] hard shortfall: {len(hard_tasks)}/{target_hard}, backfilling from full")
        extra_needed = total - len(hard_tasks) - len(full_tasks)
        if extra_needed > 0:
            used = {t.task_id for t in full_tasks}
            rem = [r for r in rows_full if r["task_id"] not in used]
            full_tasks.extend(_collect(rem, extra_needed, "full"))

    # 分层切分 70 Train / 35 Val（按 total=105 比例 2:1）
    rng.shuffle(hard_tasks)
    rng.shuffle(full_tasks)
    val_hard = round(len(hard_tasks) / 3)
    val_full = round(total / 3) - val_hard

    for i, t in enumerate(hard_tasks):
        t.split = "val" if i < val_hard else "train"
    for i, t in enumerate(full_tasks):
        t.split = "val" if i < val_full else "train"

    all_bcb = hard_tasks + full_tasks
    lib_counter = Counter(lib for t in all_bcb for lib in t.libs)
    summary = {
        "total": len(all_bcb),
        "train": sum(1 for t in all_bcb if t.split == "train"),
        "val": sum(1 for t in all_bcb if t.split == "val"),
        "hard": len(hard_tasks),
        "full": len(full_tasks),
        "top_libs": lib_counter.most_common(15),
        "filter_stats": dict(stats),
    }
    return all_bcb, summary


def count_patch_files(patch: str) -> int:
    return len(re.findall(r"^diff --git ", patch, flags=re.MULTILINE))


def ensure_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return []


def verify_swesmith_dual_state(
    repo_dir: Path,
    bug_patch: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    python_import_pkg: str,
    src_subpath: str,
    rng: random.Random,
    timeout: int = 30,
) -> tuple[bool, float, str]:
    """严格执行无 .git 快照 + 实例级 PYTHONPATH + 双态准入检验。"""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="swe_admit_") as tmp:
        tmp_path = Path(tmp) / "workspace"
        shutil.copytree(repo_dir, tmp_path, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))

        # 确保无 .git
        if (tmp_path / ".git").exists():
            return False, time.monotonic() - t0, "git_dir_leaked"

        env = os.environ.copy()
        py_entries = [str(tmp_path)]
        if src_subpath:
            py_entries.insert(0, str(tmp_path / src_subpath))
        env["PYTHONPATH"] = ":".join(py_entries)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        # 1. 断言导入路径指向当前沙箱，杜绝包阴影覆盖
        check_import = (
            f"import {python_import_pkg}, pathlib; "
            f"p = pathlib.Path({python_import_pkg}.__file__).resolve(); "
            f"w = pathlib.Path({str(tmp_path)!r}).resolve(); "
            f"assert p.is_relative_to(w), f'shadowed: {{p}} not in {{w}}'"
        )
        imp_proc = subprocess.run(
            [sys.executable, "-c", check_import],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if imp_proc.returncode != 0:
            return False, time.monotonic() - t0, f"import_shadow:{imp_proc.stderr.strip()[:120]}"

        # 2. 健康态（未注入 Bug）：FAIL_TO_PASS 必须 PASS
        try:
            healthy = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--no-header", *fail_to_pass],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, time.monotonic() - t0, "healthy_timeout"
        if healthy.returncode != 0:
            return False, time.monotonic() - t0, "healthy_fail"

        # 3. 注入 Bug 补丁（git apply 无需 .git 目录）
        apply_proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=tmp_path,
            input=bug_patch,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if apply_proc.returncode != 0:
            return False, time.monotonic() - t0, f"patch_apply_fail:{apply_proc.stderr.strip()[:120]}"

        # 4. 故障态（已注入 Bug）：FAIL_TO_PASS 必须 FAIL
        try:
            buggy = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--no-header", *fail_to_pass],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, time.monotonic() - t0, "buggy_timeout"
        if buggy.returncode == 0:
            return False, time.monotonic() - t0, "buggy_still_passed"

        # 5. 回归抽检（最多 5 个 PASS_TO_PASS）
        if pass_to_pass:
            sample_p2p = rng.sample(pass_to_pass, min(5, len(pass_to_pass)))
            try:
                p2p = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "--no-header", *sample_p2p],
                    cwd=tmp_path,
                    env=env,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                return False, time.monotonic() - t0, "p2p_timeout"
            if p2p.returncode != 0:
                return False, time.monotonic() - t0, "p2p_fail"

        return True, time.monotonic() - t0, "ok"


def build_swesmith_subset(total: int, seed: int) -> tuple[list[EvalTask], dict[str, Any]]:
    rng = random.Random(seed)
    target_repo = "swesmith/oauthlib__oauthlib.1fd52536"
    repo_slug = "oauthlib"
    repo_dir = REPOS_DIR / repo_slug
    if not repo_dir.exists():
        raise FileNotFoundError(f"Repository cache missing: {repo_dir}")

    stream = load_dataset("SWE-bench/SWE-smith-py", split="train", streaming=True)
    candidates: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for row in stream:
        if row.get("repo") != target_repo:
            continue
        stats["scanned_repo_rows"] += 1
        ps = (row.get("problem_statement") or "").strip()
        if len(ps) < 60:
            stats["skip_short_ps"] += 1
            continue
        patch = row.get("patch") or ""
        n_files = count_patch_files(patch)
        if n_files == 0 or n_files > 2:
            stats["skip_patch_files"] += 1
            continue
        f2p = ensure_list(row.get("FAIL_TO_PASS"))
        if not f2p:
            stats["skip_no_f2p"] += 1
            continue
        # 控制测试节点数，避免单次验证过慢
        if len(f2p) > 25:
            stats["skip_too_many_f2p"] += 1
            continue
        candidates.append(row)
        # 收集足够多候选（例如 3 倍目标）即可打乱验证
        if len(candidates) >= total * 3:
            break

    print(f"[SWE-smith] collected {len(candidates)} filtered candidates from {target_repo}")
    rng.shuffle(candidates)

    admitted: list[EvalTask] = []
    for row in candidates:
        if len(admitted) >= total:
            break
        f2p = ensure_list(row.get("FAIL_TO_PASS"))
        p2p = ensure_list(row.get("PASS_TO_PASS"))
        ok, elapsed, msg = verify_swesmith_dual_state(
            repo_dir=repo_dir,
            bug_patch=row["patch"],
            fail_to_pass=f2p,
            pass_to_pass=p2p,
            python_import_pkg="oauthlib",
            src_subpath="",
            rng=rng,
        )
        if not ok:
            stats[f"skip_{msg.split(':')[0]}"] += 1
            continue

        stats["admitted"] += 1
        n_files = count_patch_files(row["patch"])
        admitted.append(
            EvalTask(
                task_id=f"swesmith::{row['instance_id']}",
                source="swesmith",
                split="train",
                difficulty="repo_bugfix",
                prompt=row["problem_statement"].strip(),
                max_steps=20,
                tags=["oauthlib", f"files:{n_files}"],
                repo=target_repo,
                repo_slug=repo_slug,
                base_commit="1fd52536",
                bug_patch=row["patch"],
                fail_to_pass=f2p,
                pass_to_pass=p2p,
                python_import_pkg="oauthlib",
                src_subpath="",
                metadata={
                    "patch_files": n_files,
                    "num_f2p": len(f2p),
                    "num_p2p": len(p2p),
                    "dual_verify_sec": round(elapsed, 3),
                },
            )
        )
        if len(admitted) % 5 == 0 or len(admitted) == total:
            print(f"[SWE-smith] admitted {len(admitted)}/{total}")

    rng.shuffle(admitted)
    val_count = round(total / 3)
    for i, t in enumerate(admitted):
        t.split = "val" if i < val_count else "train"

    summary = {
        "total": len(admitted),
        "train": sum(1 for t in admitted if t.split == "train"),
        "val": sum(1 for t in admitted if t.split == "val"),
        "repo": target_repo,
        "filter_stats": dict(stats),
    }
    return admitted, summary


def write_jsonl(path: Path, tasks: list[EvalTask]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(task.model_dump_json() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 7:3 hybrid eval/RL dataset")
    parser.add_argument("--bcb-total", type=int, default=105)
    parser.add_argument("--bcb-hard-ratio", type=float, default=0.30)
    parser.add_argument("--swe-total", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.monotonic()
    bcb_tasks, bcb_summary = build_bigcodebench_subset(args.bcb_total, args.bcb_hard_ratio, args.seed)
    swe_tasks, swe_summary = build_swesmith_subset(args.swe_total, args.seed)

    all_tasks = bcb_tasks + swe_tasks
    train_tasks = [t for t in all_tasks if t.split == "train"]
    val_tasks = [t for t in all_tasks if t.split == "val"]

    train_path = DATASETS_DIR / "train.jsonl"
    val_path = DATASETS_DIR / "val.jsonl"
    manifest_path = DATASETS_DIR / "manifest.json"

    write_jsonl(train_path, train_tasks)
    write_jsonl(val_path, val_tasks)

    tracked_pkgs = ["pytest", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn", "pillow", "requests", "beautifulsoup4", "lxml", "cryptography", "pyjwt", "blinker"]
    pkg_versions = {}
    for pkg in tracked_pkgs:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    manifest = {
        "seed": args.seed,
        "python_version": sys.version.split()[0],
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "totals": {
            "all": len(all_tasks),
            "train": len(train_tasks),
            "val": len(val_tasks),
            "train_val_overlap": len({t.task_id for t in train_tasks} & {t.task_id for t in val_tasks}),
        },
        "bigcodebench": bcb_summary,
        "swesmith": swe_summary,
        "package_versions": pkg_versions,
        "files": {
            "train": str(train_path.name),
            "val": str(val_path.name),
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {manifest['elapsed_sec']}s -> train={len(train_tasks)}, val={len(val_tasks)}")
    print(json.dumps(manifest["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
