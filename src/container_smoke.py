"""Start the packaged ASGI server and check its offline endpoints."""
import json
import os
import subprocess
import sys
import time
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen


def smoke():
    base = "http://127.0.0.1:8090"
    cmd = [sys.executable, "-m", "uvicorn", "api:app", "--app-dir", "src",
           "--host", "127.0.0.1", "--port", "8090", "--no-access-log"]
    proc = subprocess.Popen(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    try:
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError("Packaged service exited early")
            try:
                with urlopen(base + "/health", timeout=3) as response:
                    status = json.load(response)
                break
            except URLError:
                time.sleep(1)
        else:
            raise TimeoutError("Packaged service unavailable")
        if status != {"status": "ok", "manifests_ready": 3}:
            raise RuntimeError(status)
        with urlopen(base + "/openapi.json", timeout=5) as response:
            if "/predict" not in json.load(response)["paths"]:
                raise RuntimeError("Missing prediction route")
        with urlopen(base + "/models", timeout=5) as response:
            if len(json.load(response)) != 3:
                raise RuntimeError("Wrong model count")
        request = Request(base + "/predict", data=b'{"text":" ","model_id":"bert"}',
                          headers={"Content-Type": "application/json"})
        try:
            urlopen(request, timeout=5)
        except HTTPError as error:
            if error.code != 422:
                raise
        else:
            raise RuntimeError("Blank input accepted")
        print("Container HTTP checks passed")
    finally:
        proc.terminate()
        proc.wait(timeout=15)


if __name__ == "__main__":
    smoke()
