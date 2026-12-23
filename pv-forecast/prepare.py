"""从课程学生包复制第三题所需的三个原始文件，保留本组的 solution.py。"""
import argparse
from pathlib import Path
from zipfile import ZipFile

Q3 = Path(__file__).resolve().parent / "q3"
FILES = {"train.csv": "train.csv", "run.py": "run.py", "solution.py": "baseline.py"}


def prepare(archive):
    with ZipFile(archive) as package:
        missing = FILES.keys() - set(package.namelist())
        if missing:
            raise SystemExit("学生包缺少文件：" + ", ".join(sorted(missing)))
        files = {Q3 / name: package.read(source) for source, name in FILES.items()}

    # 检查完所有目标再写入，避免覆盖本地改动。
    for path, data in files.items():
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f"{path.name} 已存在且内容不同，请先核对文件。")
    for path, data in files.items():
        if not path.exists():
            with path.open("xb") as output:
                output.write(data)
        print(f"已就绪  q3/{path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="课程发放的 Wanxiang_PV_Student.zip 路径")
    prepare(parser.parse_args().archive)
