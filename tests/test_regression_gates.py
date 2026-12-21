"""Offline regression tests. Never launch an engine or execute HumanEval answers."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from tools import bench_iq_3090_4070 as bench, eval_accuracy as accuracy, eval_engine as engine


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def convert_tokens_to_ids(self, token):
        return 0


def invoke(module, *args):
    log = io.StringIO()
    with patch.object(sys, "argv", [module.__name__, *args]), redirect_stdout(log), redirect_stderr(log):
        try:
            module.main()
        except SystemExit as exc:
            if isinstance(exc.code, int):
                return exc.code, log.getvalue()
            return 1, log.getvalue() + str(exc)
    return 0, log.getvalue()


def batch(*records):
    return "".join(f"=== PROMPT_IDX {i} (5 tokens) ===\n{record}" for i, record in enumerate(records))


NS_IDS = "ALL_NOSPEC_IDS:49,50\n"
DF_IDS = "ALL_DFLASH2_IDS:49,50\n"
HY_IDS = "ALL_HYBRID_IDS:49,50\n"
# Real engines always emit a statistics line with a declared token count before
# the IDs; the integrity gate requires it, so fixtures include it.
NS = "[NOSPEC] 2 tokens | 10.0 tok/s\n" + NS_IDS
DF = "[DFLASH2] 2 tokens | 10.0 tok/s\n" + DF_IDS
HY = "[HYBRID] 2 tokens | 10.0 tok/s\n" + HY_IDS
IQ_HY = "[HYBRID] 2 tokens | 10.0 tok/s\n" + DF_IDS


class ParityTests(unittest.TestCase):
    def check_engine(self, output, *args):
        with patch.object(engine, "load_tokenizer", return_value=Tokenizer()), \
             patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output)):
            return invoke(engine, *args)

    def test_quick_single_prompt_and_three_way_parity(self):
        code, log = self.check_engine(NS + DF, "--quick")
        self.assertEqual(code, 0, log)
        code, log = self.check_engine(NS + DF + HY, "--quick", "--all")
        self.assertEqual(code, 0, log)
        self.assertIn("nospec vs hybrid", log)
        for output in (NS + DF, NS + HY, DF + HY, NS + DF + HY.replace("50", "51")):
            with self.subTest(output=output):
                self.assertNotEqual(self.check_engine(output, "--quick", "--all")[0], 0)

    def test_bad_or_missing_results_never_report_bit_exact(self):
        for output in ("", NS, NS + DF.replace(",50", ""), NS + DF.replace("50", "51"),
                       (NS + DF).replace("49,50", ""), NS + DF + DF, NS + DF.replace(",", ",,"),
                       NS + "[DFLASH2] 3 tokens\n" + DF, batch(NS + DF) * 2):
            with self.subTest(output=output):
                code, log = self.check_engine(output, "--quick")
                self.assertNotEqual(code, 0, log)
                self.assertNotIn("BIT-EXACT", log)
        self.assertNotEqual(self.check_engine(batch(NS + DF))[0], 0)
        self.assertNotEqual(self.check_engine(NS + DF, "0", "--quick")[0], 0)
        with patch.object(engine, "PROMPTS", []):
            self.assertNotEqual(self.check_engine("")[0], 0)

    def check_bench(self, output, mode, *args, rc=0):
        with patch.object(bench, "_load_tok", return_value=Tokenizer()), \
             patch.object(bench, "_run_stream", return_value=(rc, output)):
            return invoke(bench, "--mode", mode, *args)

    def test_board_checks_every_requested_arm_and_prompt(self):
        for mode, record in (("both", NS + DF), ("hybrid-both", NS + IQ_HY), ("all", NS + DF + HY),
                             ("nospec", NS), ("hybrid", IQ_HY), ("dflash2", DF)):
            with self.subTest(mode=mode):
                code, log = self.check_bench(batch(*([record] * 4)), mode)
                self.assertEqual(code, 0, log)
                self.assertNotEqual(self.check_bench(batch(*([record] * 3)), mode)[0], 0)
        for record in (NS, NS + DF.replace(",50", ""), NS + DF.replace("50", "51"),
                       NS + DF + "[PARITY] 2/2 exact match (DIFF)\n"):
            self.assertNotEqual(self.check_bench(batch(NS + DF, NS + DF, NS + DF, record), "both")[0], 0)
        self.assertNotEqual(self.check_bench(batch(*([NS + DF] * 4)), "hybrid-both")[0], 0)
        self.assertEqual(self.check_bench("", "both", rc=7)[0], 7)

    def test_needle_requires_both_exact_parity_and_the_passkey(self):
        ids = ",".join(map(str, Tokenizer().encode("7492813")))
        n = len(ids.split(","))
        good = (NS + DF).replace("49,50", ids).replace("2 tokens", f"{n} tokens")
        code, log = self.check_bench(good, "both", "--needle-len", "64")
        self.assertEqual(code, 0, log)
        self.assertIn("NEEDLE_RESULT: PASS", log)
        for bad in (NS + DF, good.replace(ids, ids + ",48"), good.replace(ids, "49", 1), ""):
            self.assertNotEqual(self.check_bench(bad, "both", "--needle-len", "64")[0], 0)


def gsm_output(answer):
    ids = ",".join(map(str, Tokenizer().encode(f"#### {answer}")))
    n = len(ids.split(","))
    return f"[DFLASH2] {n} tokens | 10.0 tok/s\nALL_DFLASH2_IDS:{ids}\n"


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.prefix = Path(temp.name) / "result"
        self.gsm = [{"question": "q", "answer": "#### 12"}, {"question": "q2", "answer": "#### 13"}]
        self.he = [{"prompt": "stub", "test": "", "entry_point": "unused", "task_id": "test"}]

    def measure(self, outputs, *args, suite="gsm8k", configs="REF", he_passed=True):
        replies = [subprocess.CompletedProcess([], 0, output) for output in outputs]
        with patch.object(accuracy, "load_tokenizer", return_value=Tokenizer()), \
             patch.object(accuracy, "load_gsm8k", return_value=self.gsm), \
             patch.object(accuracy, "load_humaneval", return_value=self.he), \
             patch.object(accuracy, "check_humaneval_solution", return_value=(he_passed, "")), \
             patch.object(subprocess, "run", side_effect=replies):
            return invoke(accuracy, "--suite", suite, "--configs", configs, "--gsm-limit", "2",
                          "--he-limit", "1", "--out-prefix", str(self.prefix), *args)

    def test_measurement_has_no_self_comparison(self):
        code, log = self.measure([batch(gsm_output(12), gsm_output(12))])
        self.assertEqual(code, 0, log)
        self.assertIn("MEASUREMENT ONLY", log)
        self.assertNotIn("QUALITY GATE: PASS", log)
        self.assertIn("exact_vs_ref = N/A", log)
        summary = json.loads(Path(f"{self.prefix}_gsm8k2.json").read_text())
        self.assertNotIn("exact_seq_vs_ref", summary["REF"])
        self.assertEqual(summary["REF"]["correct"], 1)

    def test_bare_numbers_are_diagnostic_only(self):
        code, log = self.measure([batch(DF, DF)], "--min-gsm-correct", "1")
        self.assertEqual(code, 1, log)
        summary = json.loads(Path(f"{self.prefix}_gsm8k2.json").read_text())["REF"]
        self.assertEqual(summary["correct"], 0)
        self.assertIsNone(summary["details"][0]["pred"])
        self.assertEqual(summary["details"][0]["diagnostic_pred"], "12")

    def test_gates_use_unrounded_counts_for_every_configuration(self):
        perfect = batch(gsm_output(12), gsm_output(13))
        self.assertEqual(self.measure([perfect], "--min-gsm-correct", "2")[0], 0)
        code, log = self.measure([perfect, batch(gsm_output(12), gsm_output(12))],
                                 "--min-gsm-correct", "2", configs="REF,FAST4")
        self.assertEqual(code, 1, log)
        self.assertIn("FAST4: 1/2, minimum 2 => FAIL", log)
        self.assertIn("exact_vs_ref = 1/2", log)
        for ok in (False, True):
            code, log = self.measure([DF, perfect], "--min-he-passed", "1", "--min-gsm-correct", "2",
                                     suite="all", he_passed=ok)
            self.assertEqual(code, 0 if ok else 1, log)
            self.assertIn("QUALITY GATE: PASS" if ok else "QUALITY GATE: FAIL", log)

    def test_empty_or_partial_observations_are_fatal_even_without_thresholds(self):
        for output in (batch(DF), batch(DF) * 2, batch(DF, NS), batch(DF, "ALL_DFLASH2_IDS:\n"),
                       batch(DF, DF, DF), batch(DF, "[DFLASH2] 3 tokens\n" + DF)):
            with self.subTest(output=output):
                self.assertNotEqual(self.measure([output])[0], 0)
        self.assertNotEqual(self.measure([""], suite="humaneval")[0], 0)
        self.gsm.pop()
        self.assertNotEqual(self.measure([])[0], 0)

    def test_empty_configs_invalid_or_missing_thresholds_fail_before_measurement(self):
        self.assertEqual(self.measure([], configs=" , ")[0], 2)
        for args in (("--require-gate",), ("--min-gsm-correct", "0"), ("--min-gsm-correct", "3"),
                     ("--gsm-limit", "0"), ("--min-he-passed", "1")):
            self.assertEqual(self.measure([], *args)[0], 2)
        self.assertEqual(self.measure([], "--min-he-passed", "1", suite="all")[0], 2)


class NativeAcceptanceTests(unittest.TestCase):
    def test_optimized_scripts_refuse_before_engine_or_http_setup(self):
        scripts = ("check_prefill_parity", "check_prefix_cache", "check_iq_draft_cache",
                   "check_ple_defaults", "check_kv_resident", "check_iq_vision_prefix",
                   "check_iq_vision_rope", "check_vision_cache", "test_cli_prompt_validation",
                   "test_df_vocab_validation")
        for script in scripts:
            for flags, optimize in ((["-OO"], "0"), ([], "1")):
                with self.subTest(script=script, flags=flags):
                    env = dict(os.environ, PYTHONOPTIMIZE=optimize, QWEN4_PORT="invalid")
                    env.pop("M", None)
                    path = Path(__file__).with_name(script + ".py")
                    proc = subprocess.run([sys.executable, *flags, str(path), "./missing-fake-engine"],
                                          env=env, text=True, capture_output=True, timeout=10)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("PYTHONOPTIMIZE", proc.stderr)
                    self.assertNotIn("PASS", proc.stdout)

    def test_prefill_rejects_incomplete_engine_output(self):
        script = Path(__file__).with_name("check_prefill_parity.py")
        fake = "import sys; sys.stdin.read(); sys.stdout.write(sys.argv[1])"
        complete = "T 248046\nDONE 1\n"
        for output, error in (("", "READY"), ("READY\n", "completed streams"),
                              ("READY\nT 1\nDONE 2\n", "after 1 tokens"),
                              ("READY\nT 1\nDONE 1\n", "without a stop token"),
                              ("READY\n" + complete * 11 + "T 1\n", "missing DONE"),
                              ("READY\n" + complete * 11, "prefix-cache counts")):
            with self.subTest(error=error):
                proc = subprocess.run([sys.executable, str(script), sys.executable, "-c", fake, output],
                                      env=dict(os.environ, PYTHONOPTIMIZE="0"), text=True,
                                      capture_output=True, timeout=10)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(error, proc.stderr)
                self.assertNotIn("PASS", proc.stdout)


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires bash")
class RegressionScriptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def tier(self, name, **options):
        # Capture child argv in the real harness logs without running any GPU tests.
        env = dict(os.environ, TMPDIR=str(self.root), OUT="", BIN=sys.executable, BIN_B4=sys.executable,
                   TEST_PYTHON=sys.executable, PYTHONOPTIMIZE="0", PY="record_test",
                   GSM_MIN_CORRECT="", HE_MIN_PASSED="", SCORE_RESULT="QUALITY GATE: PASS")
        env.update(options)
        script = Path(__file__).with_name("run_dev_regression.sh")
        fixture = '''optimized_python() {
            [[ $1 == -c ]] || return 42
            "$TEST_PYTHON" -O "$@"
        }
        record_test() {
            if [[ $1 == -c ]]; then "$TEST_PYTHON" "$@"; return; fi
            echo "$*"
            if [[ $1 == tools/eval_accuracy.py ]]; then
                echo "$SCORE_RESULT"
                "$TEST_PYTHON" -c 'import sys,json,os; a=sys.argv[1:]; o=lambda n:a[a.index(n)+1] if n in a else None; s=o("--suite"); p=o("--out-prefix"); g=lambda k:int(os.environ.get(k,"0")); (json.dump({"IQ":{"correct":g("GSM_MIN_CORRECT"),"total":200}},open(p+"_gsm8k200.json","w")) if s=="gsm8k" else json.dump({"IQ":{"passed":g("HE_MIN_PASSED"),"total":164}},open(p+"_humaneval164.json","w")) if s=="humaneval" else None)' "$@"
            fi
        }
        source "$0" "$1"'''
        return subprocess.run(["bash", "-c", fixture, str(script), name], env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def test_optimized_interpreter_stops_before_any_tier(self):
        for tier in ("cpu", "gpu", "quality", "all", "b4"):
            for options in ({"PYTHONOPTIMIZE": "1"}, {"PY": "optimized_python"}):
                with self.subTest(tier=tier, options=options):
                    proc = self.tier(tier, **options)
                    self.assertNotEqual(proc.returncode, 0, proc.stdout)
                    self.assertIn("PYTHONOPTIMIZE", proc.stdout)
                    self.assertIn("RESULT: FAIL", proc.stdout)
                    self.assertNotIn("===", proc.stdout)

    def test_missing_or_non_executable_binary_fails(self):
        file = self.root / "not-executable"
        file.touch()
        for path in (file, self.root / "missing", self.root):
            for tier, key in (("gpu", "BIN"), ("quality", "BIN"), ("b4", "BIN_B4"), ("b4", "BIN")):
                with self.subTest(path=path, tier=tier, key=key):
                    proc = self.tier(tier, **{key: str(path)})
                    self.assertNotEqual(proc.returncode, 0, proc.stdout)
                    self.assertIn("RESULT: FAIL", proc.stdout)

    def test_no_tests_and_failing_children_cannot_pass(self):
        self.assertNotEqual(self.tier("cpu").returncode, 0)
        self.assertNotEqual(self.tier("gpu", PY=shutil.which("true")).returncode, 0)
        self.assertNotEqual(self.tier("gpu", PY=shutil.which("false")).returncode, 0)
        for options in ({"PY": shutil.which("false")}, {"SCORE_RESULT": "MEASUREMENT ONLY"}):
            proc = self.tier("quality", GSM_MIN_CORRECT="1", HE_MIN_PASSED="1", **options)
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertNotEqual(self.tier("quality").returncode, 0)
        self.assertNotEqual(self.tier("quality", GSM_MIN_CORRECT="1").returncode, 0)

    def test_repeatable_quality_runs_cover_both_pairs_and_forward_counts(self):
        for _ in range(2):
            proc = self.tier("quality", GSM_MIN_CORRECT="17", HE_MIN_PASSED="23")
            self.assertEqual(proc.returncode, 0, proc.stdout)
        logs = list(self.root.glob("devreg-out.*"))
        self.assertEqual(len(logs), 2)
        for log in logs:
            for mode in ("both", "hybrid-both"):
                for kind in ("board", "gate"):
                    self.assertIn(f"--mode {mode} ", (log / f"{kind}-{mode}.log").read_text())
            self.assertIn("--require-gate --min-gsm-correct 17", (log / "gsm.log").read_text())
            self.assertIn("--require-gate --min-he-passed 23", (log / "he.log").read_text())
