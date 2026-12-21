import argparse
import os
import subprocess
import sys


BUDGET_RATIOS = (0.01, 0.02, 0.03, 0.04, 0.05)


def main():
    # region 实验设计 ================================================
    # T9 泛化循环实验：按 T5 的预算顺序循环执行 T9 RPP/SSP 对比。
    # clean model 与 savedata 由同一 run_key 的 T9 准备阶段提供。
    # endregion =====================================================

    parser = argparse.ArgumentParser()
    parser.add_argument("--run_key", type=str, required=True)
    parser.add_argument("--seed", type=int, default=1)
    args, remaining_args = parser.parse_known_args()

    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "T9_generalization_exp.py",
    )

    for ratio in BUDGET_RATIOS:
        ratio_percent = int(round(ratio * 100))
        suffix = f"ratio_{ratio_percent:02d}pct_seed_{args.seed}"
        command = [
            sys.executable,
            script_path,
            "--run_key",
            args.run_key,
            "--seed",
            str(args.seed),
            "--poison_ratio_override",
            str(ratio),
            "--exp_suffix",
            suffix,
            *remaining_args,
        ]
        print(
            f"[T9 loop] run_key={args.run_key} | seed={args.seed} | "
            f"poison_ratio={ratio:.0%}",
            flush=True,
        )
        subprocess.run(command, check=True)

    print(
        f"[T9 loop] completed | run_key={args.run_key} | "
        f"seed={args.seed} | groups={len(BUDGET_RATIOS)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
