"""Render the real chart and check references across the Kubernetes resources."""

import shutil
import subprocess

import pytest
import yaml

HELM = shutil.which("helm")
pytestmark = pytest.mark.skipif(HELM is None, reason="Helm CLI is required")


def render(*params):
    assert HELM is not None
    args = [HELM, "template", "lab", "helm/titanic"]
    for value in params:
        args.extend(["--set", value])
    text = subprocess.check_output(args, encoding="utf-8")
    return {d["kind"]: d for d in yaml.safe_load_all(text) if d}


def test_default_release():
    docs = render("quota=true")
    hpa = docs["HorizontalPodAutoscaler"]["spec"]
    dep = docs["Deployment"]
    pod = dep["spec"]["template"]["spec"]
    assert "replicas" not in dep["spec"]
    assert hpa["scaleTargetRef"]["name"] == dep["metadata"]["name"]
    assert (hpa["minReplicas"], hpa["maxReplicas"]) == (2, 5)
    assert hpa["metrics"][0]["resource"]["target"]["averageUtilization"] == 70
    api = pod["containers"][0]
    assert api["resources"]["requests"]["cpu"] == "100m"
    assert api["env"][0]["valueFrom"]["secretKeyRef"]["name"] == docs["Secret"]["metadata"]["name"]
    assert docs["Secret"]["data"]["API_KEY"]
    assert api["volumeMounts"][0]["readOnly"] is True
    claim = pod["volumes"][0]["persistentVolumeClaim"]["claimName"]
    assert claim == docs["PersistentVolumeClaim"]["metadata"]["name"]
    assert (
        docs["ConfigMap"]["data"]["MODEL_DIR"].replace("/models/", "/volume/")
        == pod["initContainers"][0]["args"][1]
    )
    assert (
        "ResourceQuota" in docs and docs["Pod"]["metadata"]["annotations"]["helm.sh/hook"] == "test"
    )


def test_external_storage_and_static_scale():
    docs = render(
        "autoscaling.enabled=false", "replicas=3", "existingSecret=my-key", "existingClaim=weights"
    )
    assert not {"Secret", "PersistentVolumeClaim", "HorizontalPodAutoscaler"} & docs.keys()
    dep = docs["Deployment"]["spec"]
    pod = dep["template"]["spec"]
    assert dep["replicas"] == 3 and "initContainers" not in pod
    assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"] == "weights"
    assert pod["containers"][0]["env"][0]["valueFrom"]["secretKeyRef"]["name"] == "my-key"


def test_ephemeral_mode():
    docs = render("persistence.enabled=false")
    assert "PersistentVolumeClaim" not in docs
    assert "volumes" not in docs["Deployment"]["spec"]["template"]["spec"]
    assert docs["ConfigMap"]["data"]["MODEL_DIR"] == "/models"


def test_bad_scaling_limits():
    with pytest.raises(subprocess.CalledProcessError):
        render("autoscaling.minReplicas=6")
