import argparse
import json
import logging
import os
from typing import Any, Optional

from date_validation_engine import validate_dates_from_ocr, validate_invoice_dates_from_ocr


logger = logging.getLogger(__name__)


def _parse_day_first(v: str) -> Optional[bool]:
    v = v.strip().lower()
    if v in {"auto", "none"}:
        return None
    if v in {"true", "t", "1", "yes", "y"}:
        return True
    if v in {"false", "f", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("day_first must be one of: auto|true|false")


def _run_ocr(
    image_path: str,
    *,
    det_model: str,
    rec_model: str,
    use_doc_orientation_classify: bool,
    use_doc_unwarping: bool,
    use_textline_orientation: bool,
) -> Any:
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        text_detection_model_name=det_model,
        text_recognition_model_name=rec_model,
        use_doc_orientation_classify=use_doc_orientation_classify,
        use_doc_unwarping=use_doc_unwarping,
        use_textline_orientation=use_textline_orientation,
    )

    return ocr.predict(image_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PaddleOCR + date validation")
    parser.add_argument("--image", required=True, help="Path to input image (png/jpg/pdf page image)")

    parser.add_argument(
        "--mode",
        choices=["generic", "invoice", "both"],
        default="both",
        help="Which validation to run",
    )

    parser.add_argument(
        "--day-first",
        type=_parse_day_first,
        default=None,
        help="auto|true|false. Use true for DD/MM/YYYY, false for MM/DD/YYYY",
    )

    parser.add_argument("--allow-two-digit-year", action="store_true", help="Allow YY years (pivoted to 19xx/20xx)")
    parser.add_argument("--no-future", action="store_true", help="Reject future dates (generic mode)")
    parser.add_argument("--min-year", type=int, default=1900)
    parser.add_argument("--max-year", type=int, default=2100)

    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--indent", type=int, default=2, help="JSON indent")

    parser.add_argument(
        "--det-model",
        default="PP-OCRv5_mobile_det",
        help="Text detection model name (PP-OCRv5 mobile by default)",
    )
    parser.add_argument(
        "--rec-model",
        default="PP-OCRv5_mobile_rec",
        help="Text recognition model name (PP-OCRv5 mobile by default)",
    )
    parser.add_argument("--use-doc-orientation-classify", action="store_true")
    parser.add_argument("--use-doc-unwarping", action="store_true")
    parser.add_argument("--use-textline-orientation", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    if not os.path.exists(args.image):
        print(
            json.dumps(
                {
                    "final_status": "ERROR",
                    "error_reason": "Input path does not exist",
                    "details": args.image,
                },
                indent=args.indent,
            )
        )
        return 2

    if os.path.isdir(args.image):
        print(
            json.dumps(
                {
                    "final_status": "ERROR",
                    "error_reason": "--image must be a file path, not a folder",
                    "details": "Pass a single image file like C:/path/to/sample.png",
                },
                indent=args.indent,
            )
        )
        return 2

    try:
        ocr_result = _run_ocr(
            args.image,
            det_model=args.det_model,
            rec_model=args.rec_model,
            use_doc_orientation_classify=args.use_doc_orientation_classify,
            use_doc_unwarping=args.use_doc_unwarping,
            use_textline_orientation=args.use_textline_orientation,
        )

        out = {}
        if args.mode in {"generic", "both"}:
            out["generic"] = validate_dates_from_ocr(
                ocr_result,
                no_future=args.no_future,
                min_year=args.min_year,
                max_year=args.max_year,
                allow_two_digit_year=args.allow_two_digit_year,
                day_first=args.day_first,
            )

        if args.mode in {"invoice", "both"}:
            out["invoice"] = validate_invoice_dates_from_ocr(
                ocr_result,
                min_year=args.min_year,
                max_year=args.max_year,
                allow_two_digit_year=args.allow_two_digit_year,
                day_first=args.day_first,
                invoice_date_no_future=True,
            )

        print(json.dumps(out if args.mode == "both" else next(iter(out.values())), indent=args.indent))
        return 0
    except ModuleNotFoundError as e:
        logger.error("Missing dependency: %s", e)
        print(
            json.dumps(
                {
                    "final_status": "ERROR",
                    "error_reason": "Missing dependency. Install paddlepaddle (CPU) and paddleocr before running.",
                    "details": str(e),
                },
                indent=args.indent,
            )
        )
        return 2
    except ImportError as e:
        msg = str(e)
        if "_pyclipper" in msg or "pyclipper" in msg:
            logger.exception("Failed")
            print(
                json.dumps(
                    {
                        "final_status": "ERROR",
                        "error_reason": "pyclipper DLL load failed (Windows runtime missing)",
                        "details": msg,
                        "how_to_fix": [
                            "Install Microsoft Visual C++ Redistributable 2015-2022 (x64)",
                            "Then restart terminal and retry",
                            "If still failing: reinstall pyclipper: py -3.10 -m pip install --force-reinstall --no-cache-dir pyclipper",
                        ],
                    },
                    indent=args.indent,
                )
            )
            return 2
        raise
    except Exception as e:
        logger.exception("Failed")
        print(
            json.dumps(
                {
                    "final_status": "ERROR",
                    "error_reason": "Runtime error",
                    "details": str(e),
                },
                indent=args.indent,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
