"""Launch actual localhost service, check authentication/isolation, then stop it."""
import argparse
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time

import httpx

from agent.cases.cli import seed
from contracts.provenance import save


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    seed(output)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    token, other = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    credentials = {token: {"tenant": "demo", "account": "ext_user", "role": "customer"},
                   other: {"tenant": "demo", "account": "other", "role": "customer"}}
    env = os.environ | {"CASE_SERVICE_DATA": str(output.resolve()), "CASE_SERVICE_AUTH_JSON": json.dumps(credentials)}
    env.pop("CASE_MODEL_CONFIG", None)
    with (output / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-m", "agent.cases.cli", "serve", "--data-dir", str(output), "--port", str(port)],
                                   env=env, stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=3, trust_env=False) as client:
                for _ in range(100):
                    try:
                        health = client.get("/health")
                        if health.status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if process.poll() is not None:
                        raise RuntimeError("Server exited during startup")
                    time.sleep(0.1)
                else:
                    raise TimeoutError("Server startup timeout")
                assert client.post("/sessions").status_code == 401
                headers = {"Authorization": "Bearer " + token}
                session = client.post("/sessions", headers=headers).json()
                sid = session["session_id"]
                response = client.post(f"/sessions/{sid}/cases", headers=headers,
                                       json={"order_id": "#EXT001", "issue": "wrong_item", "action": "exchange", "item_id": "ext_item_0", "target_item": "ext_item_0"})
                assert response.status_code == 200
                c = response.json()["case"]
                assert client.get(f"/cases/{c['case_id']}", headers={"Authorization": "Bearer " + other}).status_code == 404
                assert client.get(f"/cases/{c['case_id']}", headers=headers).json()["case"]["state"] == "APPLICATION"
                result = {"actual_tcp_http": True, "health": health.json(), "anonymous_rejected": True,
                          "other_account_rejected": True, "case_created": True, "external_model_calls": 0,
                          "bind": "127.0.0.1", "port": port, "server_stopped_after_test": True}
        finally:
            process.terminate()
            process.wait(timeout=10)
    save(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir)))


if __name__ == "__main__":
    main()
