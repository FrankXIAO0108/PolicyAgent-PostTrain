"""Initialize or serve the local simulated case API. No real merchant connection."""
import argparse
from datetime import date
import json
from pathlib import Path

from agent.cases.backend import SimulatedMerchant
from contracts.provenance import ROOT


def seed(directory):
    from agent.runtime import extension_environment
    from agent.write_contract import money
    from tau2.data_model.message import ToolCall
    env = extension_environment()
    def read(name, **arguments):
        return json.loads(env.get_response(ToolCall(id="seed-" + name, name=name, arguments=arguments)).content)
    order = read("get_order_details", order_id="#EXT001")
    product = read("get_product_details", product_id="ext_product")
    value = {"tenant": "demo", "owner": "ext_user", "order_id": order["order_id"],
             "status": order["status"], "delivered_on": date.today().isoformat(), "ordered_on": date.today().isoformat(), "logistics": "delivered",
             "items": {i["item_id"]: {"name": i["name"], "product_id": i["product_id"],
                       "price_cents": int(money(i["price"]) * 100), "options": i["options"]} for i in order["items"]},
             "variants": {k: {"product_id": product["product_id"], "price_cents": int(money(v["price"]) * 100),
                               "available": v["available"], "options": v["options"]} for k,v in product["variants"].items()},
             "shipping_cents": 800, "currency": "USD", "payment_method": "credit_card_ext",
             "source": "tau2 synthetic extension public tool reads; dates/shipping fee are project-authored simulation facts"}
    backend = SimulatedMerchant(Path(directory) / "merchant.sqlite3")
    backend.seed(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "serve"])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "init":
        print(json.dumps(seed(args.data_dir), ensure_ascii=False, indent=2))
    else:
        import os
        import uvicorn
        os.environ["CASE_SERVICE_DATA"] = str(args.data_dir.resolve())
        if not os.environ.get("CASE_SERVICE_AUTH_JSON"):
            parser.error("Set CASE_SERVICE_AUTH_JSON with server-owned token/tenant/account/role mappings")
        os.environ.setdefault("POLICYAGENT_PROJECT_ROOT", str(ROOT))
        uvicorn.run("agent.cases.api:app_from_env", factory=True, host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
