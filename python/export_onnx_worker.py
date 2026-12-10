import argparse
import contextlib
import json
import os
import sys
import traceback


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"Ultralytics is not installed in Python runtime: {exc}",
                }
            )
        )
        sys.exit(1)

    try:
        import onnx  # type: ignore  # noqa: F401
    except Exception:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Python package 'onnx' is required to export .onnx models. Run: pip install onnx onnxslim",
                }
            )
        )
        sys.exit(1)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            model = YOLO(args.weights)
            exported_path = model.export(format="onnx", imgsz=args.imgsz)

        exported_str = str(exported_path or "")
        if not exported_str or not os.path.exists(exported_str):
            candidate = os.path.splitext(args.weights)[0] + ".onnx"
            if os.path.exists(candidate):
                exported_str = candidate

        if not exported_str or not os.path.exists(exported_str):
            raise RuntimeError("Ultralytics did not produce an .onnx file.")

        if os.path.abspath(exported_str) != os.path.abspath(args.out):
            import shutil

            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            shutil.move(exported_str, args.out)

        print(json.dumps({"ok": True, "onnxPath": args.out}))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
