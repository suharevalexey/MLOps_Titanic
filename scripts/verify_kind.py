"""Install and verify a release exclusively in an explicitly named kind cluster."""

import argparse
import json
import subprocess
import time

METRICS = (
    "https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.9.2/components.yaml"
)


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True, encoding="utf-8", timeout=370).strip()


def verify(cluster: str, tag: str, scale: bool) -> None:
    context = "kind-" + cluster
    if cluster not in command("kind", "get", "clusters").splitlines():
        raise ValueError("The requested kind cluster is missing")
    k = ["kubectl", "--context", context]
    ns = k + ["-n", "titanic"]
    helm = ["helm", "--kube-context", context, "-n", "titanic"]
    api = ns + ["exec", "deployment/titanic", "-c", "api", "--", "python", "-c"]
    stamp = 'import os; print(os.stat(os.environ["MODEL_DIR"]+"/model.onnx").st_mtime_ns)'
    volume = ns + ["get", "pvc", "titanic-models", "-o", "jsonpath={.spec.volumeName}"]
    print(command(*k, "apply", "-f", METRICS))
    # Restricted to a disposable kind lab with locally issued kubelet certificates.
    patch = [
        {
            "op": "add",
            "path": "/spec/template/spec/containers/0/args/-",
            "value": "--kubelet-insecure-tls",
        }
    ]
    system = k + ["-n", "kube-system"]
    flags = command(
        *system,
        "get",
        "deploy/metrics-server",
        "-o",
        "jsonpath={.spec.template.spec.containers[0].args}",
    )
    if "--kubelet-insecure-tls" not in flags:
        command(
            *system, "patch", "deployment", "metrics-server", "--type=json", "-p", json.dumps(patch)
        )
    command(*system, "rollout", "status", "deploy/metrics-server", "--timeout=180s")
    print(
        command(
            *helm,
            "upgrade",
            "--install",
            "titanic",
            "helm/titanic",
            "--create-namespace",
            "--wait",
            "--atomic",
            "--timeout",
            "4m",
            "--set-string",
            "image.tag=" + tag,
            "--set",
            "quota=true",
        )
    )
    print(command(*helm, "test", "titanic", "--logs"))
    command(*ns, "wait", "--for=condition=ScalingActive", "hpa/titanic", "--timeout=180s")
    print(command(*ns, "get", "deployment,svc,configmap,pvc,hpa,resourcequota"))
    claim = command(*volume)
    before = command(*api, stamp)
    command(*ns, "rollout", "restart", "deployment/titanic")
    command(*ns, "rollout", "status", "deployment/titanic", "--timeout=180s")
    if not claim or claim != command(*volume) or before != command(*api, stamp):
        raise RuntimeError("Model or volume changed during a rolling restart")
    print(command(*helm, "test", "titanic", "--logs"))
    print("HPA active. Volume and model timestamp unchanged after restart.")
    if scale:
        # Measure the HPA response to bounded local inference, without network traffic.
        code = """
import os, time, numpy as np, onnxruntime as ort
model=ort.InferenceSession(os.environ["MODEL_DIR"]+"/model.onnx",providers=["CPUExecutionProvider"])
batch=np.zeros((256,model.get_inputs()[0].shape[1]),dtype=np.float32)
stop=time.monotonic()+60
while time.monotonic()<stop:
    model.run(None,{"features":batch})
"""
        command(*api, code)
        for _ in range(12):
            obj = json.loads(command(*ns, "get", "hpa/titanic", "-o", "json"))
            if obj["status"].get("currentReplicas", 0) > obj["spec"]["minReplicas"]:
                print(command(*ns, "get", "hpa/titanic"))
                return
            time.sleep(5)
        raise RuntimeError("No increase above the HPA minimum was observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cluster")
    parser.add_argument("tag")
    parser.add_argument("--scale-test", action="store_true")
    args = parser.parse_args()
    verify(args.cluster, args.tag, args.scale_test)
