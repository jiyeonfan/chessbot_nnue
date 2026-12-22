import json
import time
import urllib.request

for name in ["cozy-chess", "viriformat", "bullet_lib", "marlinformat", "fastchess"]:
    print("==", name)
    try:
        req = urllib.request.Request(
            f"https://crates.io/api/v1/crates/{name}",
            headers={"User-Agent": "chessbot-setup (angelo@example.com)"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r)
        c = d.get("crate", {})
        print("max:", c.get("max_version"), "| updated:", c.get("updated_at"))
        print("desc:", c.get("description"))
        print("vers:", [v["num"] for v in d.get("versions", [])[:10]])
    except Exception as e:
        print("ERR", e)
    time.sleep(1.2)
