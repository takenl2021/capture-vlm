"""起動前のGPU空き確認・待機ユーティリティ"""
import sys
import time


def wait_for_gpu(min_free_gib: float, poll_interval: int = 60) -> None:
    """十分な空きGPUが現れるまで待機する。

    - サーバーに総容量 min_free_gib GiB 以上のGPUが1台もない場合 → ユーザーに続行確認
    - 該当GPUが存在するが現在すべて使用中の場合 → 空くまで待機
    """
    import torch

    GiB = 1024 ** 3
    n = torch.cuda.device_count()

    # 総容量が min_free_gib 以上のGPUを列挙
    capable = []
    for i in range(n):
        _, total = torch.cuda.mem_get_info(i)
        if total / GiB >= min_free_gib:
            capable.append(i)

    if not capable:
        # サーバー上に十分な容量のGPUが存在しない
        print(f"警告: {min_free_gib:.1f} GiB 以上の総容量を持つGPUがこのサーバーには存在しません。")
        for i in range(n):
            _, total = torch.cuda.mem_get_info(i)
            name = torch.cuda.get_device_name(i)
            print(f"  GPU {i} ({name}): 総容量 {total / GiB:.1f} GiB")
        try:
            ans = input("このまま続行しますか？ [y/N]: ").strip().lower()
        except EOFError:
            ans = ""
        if ans != "y":
            print("中断しました。")
            sys.exit(0)
        return

    # 空きが十分なGPUが現れるまで待機
    while True:
        available = [i for i in capable if torch.cuda.mem_get_info(i)[0] / GiB >= min_free_gib]
        if available:
            return
        parts = []
        for i in capable:
            free, total = torch.cuda.mem_get_info(i)
            name = torch.cuda.get_device_name(i)
            parts.append(f"GPU {i} ({name}): 空き {free / GiB:.1f}/{total / GiB:.1f} GiB")
        print(f"GPUが埋まっています ({'; '.join(parts)})。{poll_interval}秒後に再確認します…")
        time.sleep(poll_interval)
