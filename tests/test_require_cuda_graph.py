# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""Required Graph validation must never silently accept ordinary fallback."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_graph_checker", ROOT / "scripts/verify_native_cpu.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def ready():
    return dict(required=True, encoder=dict(status="ready", nodes=10, reason=""),
                decoder=dict(status="ready", nodes=200, reason=""))


class GraphEvidenceTests(unittest.TestCase):
    def test_both_nonempty_ready_graphs_are_mandatory(self):
        self.assertEqual(native.validate_required_graph(ready()), ready())
        invalid = [None, {}, dict(ready(), required=False)]
        for role in ("encoder", "decoder"):
            for key, value in (("status", "fallback"), ("status", "disabled"), ("nodes", 0),
                               ("nodes", True), ("nodes", 1.5), ("reason", "capture failed")):
                item = ready(); item[role][key] = value; invalid.append(item)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                native.validate_required_graph(value)
        changed = ready(); changed["decoder"]["nodes"] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            native.validate_required_graph(changed, ready())

    def test_completion_requires_exact_counts_and_final_ready(self):
        end = dict(schema="anchor_offline_graph_completion_v1", passed=True,
                   cuda_graph=ready(), replay_counts=dict(encoder=16, decoder=16))
        self.assertEqual(native.validate_graph_completion(end, ready(), 16), end)
        for key, value in (("schema", "ordinary_completion"), ("passed", False),
                           ("cuda_graph", None), ("replay_counts", dict(encoder=16, decoder=15)),
                           ("replay_counts", dict(encoder=True, decoder=16))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                native.validate_graph_completion(dict(end, **{key: value}), ready(), 16)
        with self.assertRaises(ValueError):
            native.validate_graph_completion(end, ready(), 0)

    def test_cpu_rejected_before_model_access(self):
        with patch.object(native, "resolve_policy", side_effect=AssertionError("unexpected model access")):
            with self.assertRaisesRegex(ValueError, "requires --backend tensorrt"):
                native.run("cpu", require_cuda_graph=True)
        with self.assertRaisesRegex(ValueError, "requires --backend tensorrt"):
            native.cpp_checks({}, {}, "cpu", require_cuda_graph=True)

    def test_sim_cpu_flag_rejected_before_any_simulator_or_model_access(self):
        spec = importlib.util.spec_from_file_location("graph_sim_test", ROOT / "scripts/sim2sim.py")
        sim = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"mujoco": SimpleNamespace()}):
            spec.loader.exec_module(sim)
        with patch.object(sim.sys, "argv", ["sim2sim.py", "--output", "/unused", "--require-cuda-graph"]), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            sim.main()
        self.assertEqual(caught.exception.code, 2)

    def test_actual_cpp_flag_parser_preserves_positionals_and_rejects_duplicates(self):
        code = (ROOT / "deploy/offline/offline_policy.cpp").read_text()
        function = code[code.index("bool ParseRequireCudaGraphArgument("):code.index("int main(")]
        compiler = shutil.which("c++") or shutil.which("g++")
        self.assertIsNotNone(compiler)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary); source=directory/"cli.cpp"; binary=directory/"cli"
            source.write_text('#include <string>\n#include <stdexcept>\n#include <iostream>\n'+function+r'''
int main(int argc,char** argv) {
    try { auto required=ParseRequireCudaGraphArgument(argc,argv);
          std::cout<<required<<" "<<argc;
          for(int i=1;i<argc;++i)std::cout<<" "<<argv[i];
          return argv[argc]==nullptr?0:3; }
    catch(const std::exception& e){std::cerr<<e.what();return 2;}
}
''')
            subprocess.run([compiler,"-std=c++17",str(source),"-o",str(binary)],check=True,capture_output=True)
            for args, expected in [(["a","b"],"0 3 a b"),
                                   (["--require-cuda-graph","--numeric","a","--feedback-decoder-recipe","v7"],
                                    "1 5 --numeric a --feedback-decoder-recipe v7"),
                                   (["a","--require-cuda-graph","b"],"1 3 a b")]:
                result=subprocess.run([str(binary),*args],capture_output=True,text=True,check=True)
                self.assertEqual(result.stdout,expected)
            result=subprocess.run([str(binary),"--require-cuda-graph","a","--require-cuda-graph"],capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertIn("Duplicate",result.stderr)

    def test_all_native_cases_require_startup_every_tick_and_completion(self):
        from validate_feedback_engine import DIAGNOSTIC_OUTPUTS, DEFAULT_DECODER_RECIPE, decoder_recipe
        selected = native.GRAPH_REQUIRED_RECIPE
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); binary=root/"deploy/target/release/anchor_offline_policy_trt"
            binary.parent.mkdir(parents=True);binary.write_bytes(b"fixture binary identity")
            package=dict(models={k:root/(k+".onnx") for k in ("encoder","decoder")},
                         fk=root/"fk.xml",config=root/"config.yaml",diagnostics=DIAGNOSTIC_OUTPUTS,samples=2)
            arrays={"encoder_input":np.zeros((2,327),np.float32),"native_token":np.zeros((2,64),np.float32)}
            for mode,selector in (("reference",1),("reconstructed",0)):
                arrays[f"decoder_{mode}_input"]=np.zeros((2,1319),np.float32)
                arrays[f"decoder_{mode}_input"][:,-1]=selector
                for name,width in {"action":29,**DIAGNOSTIC_OUTPUTS}.items():
                    arrays[f"{mode}_native_{name}"]=np.zeros((2,width),np.float32)
            calls=[]; damage=None
            def runner(command,**kwargs):
                calls.append(command);mode=command[7]
                self.assertEqual(command[-1],"--require-cuda-graph")
                meta=dict(schema="anchor_offline_policy_v1",backend="tensorrt",onnxruntime="1.16.3",
                          deployment_contract="anchor_feedback_v1",decoder_width=1319,feedback_diagnostics=True,
                          error_source=mode,decoder_recipe=selected,
                          decoder_compile_recipe=decoder_recipe(True,selected)[0],
                          decoder_engine=dict(path="engine.trt",sha256="a"*64,payload_sha256="b"*64,header="c"*64),
                          cuda_graph=ready())
                rows=[]
                for i,line in enumerate(kwargs["input"].splitlines()):
                    request=json.loads(line)
                    row=dict(tick=i,token=[0.]*64,encoder_input=request["encoder_input"],
                             decoder_input=request["decoder_input"],cuda_graph=ready())
                    row.update({name:[0.]*width for name,width in {"action":29,**DIAGNOSTIC_OUTPUTS}.items()})
                    rows.append(row)
                end=dict(schema="anchor_offline_graph_completion_v1",passed=True,cuda_graph=ready(),
                         replay_counts=dict(encoder=2,decoder=2))
                if damage=="startup":meta.pop("cuda_graph")
                if damage=="tick":rows[1]["cuda_graph"]["decoder"]["status"]="fallback"
                if damage=="count":end["replay_counts"]["decoder"]=1
                if damage=="end":end["cuda_graph"]["encoder"]["status"]="fallback"
                output=[meta,*rows] + ([] if damage=="missing" else [end])
                return SimpleNamespace(returncode=0,stderr="",stdout="\n".join(map(json.dumps,output))+"\n")
            with patch.object(native,"ROOT",root),patch.object(native.subprocess,"run",side_effect=runner):
                report=native.cpp_checks(package,arrays,"tensorrt",decoder_selection=selected)
                self.assertTrue(report["passed"])
                self.assertEqual(len(calls),4)
                self.assertEqual(set(report["graph_completions"]),{"reference/fixed","reference/end_to_end","reconstructed/fixed","reconstructed/end_to_end"})
                for damage in ("startup","tick","count","end","missing"):
                    with self.subTest(damage=damage),self.assertRaises(ValueError):
                        native.cpp_checks(package,arrays,"tensorrt",decoder_selection=selected)


if __name__=="__main__":unittest.main()
