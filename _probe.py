import os
import re

from dotenv import load_dotenv
from camoufox.sync_api import Camoufox

load_dotenv()

with Camoufox(headless=True) as browser:
    page = browser.new_page()
    page.context.add_cookies(
        [{"name": "spip_session", "value": os.environ.get("SPIP_SESSION", ""), "domain": ".root-me.org", "path": "/"}]
    )
    page.goto("https://www.root-me.org/fr/Challenges/App-Script/", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(4000)
    html = page.content()

# find anchors to actual challenges (slug after App-Script/)
links = re.findall(r'href="([^"]*?/Challenges/App-Script/[A-Za-z0-9][^"]*?)"', html)
print("challenge-ish links found:", len(set(links)))
for u in list(dict.fromkeys(links))[:8]:
    print("  ", u)

# print HTML around a known-solved challenge (Bash-System-1) vs the row structure
for marker in ["Bash-System-1", "ELF32-System-2"]:
    idx = html.find(marker)
    print(f"\n===== context around {marker} (idx={idx}) =====")
    if idx != -1:
        print(html[idx - 400 : idx + 200])
