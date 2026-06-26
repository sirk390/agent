import argparse
import os
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Run several eval episodes back-to-back to accumulate trajectories.")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--case", default="rootme_solve_5")
    parser.add_argument("--duration", default="22m")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.environ.get("SPIP_SESSION"):
        raise RuntimeError("Set SPIP_SESSION to the Root-Me spip_session cookie value")
    for episode in range(1, args.episodes + 1):
        print(f"\n========== episode {episode}/{args.episodes} ({args.case}) ==========", flush=True)
        subprocess.run(
            [sys.executable, "web_agent.py", "--case", args.case, "--no-headless", "--duration", args.duration, "--quiet"],
            env=os.environ,
        )
    subprocess.run([sys.executable, "build_dataset.py"], env=os.environ)


if __name__ == "__main__":
    main()
