"""
Reads the numbers of time signatures and of multi-measure rests. The transformer reads
only the beat type of a time signature and can't count the measures of a multi-measure
rest. A small CNN reads a crop of the staff around the symbol: the numerator and the
denominator of a time signature, and the number above a multi-measure rest.
"""

import json
import logging
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from homr import constants
from homr.model import BarLine, Staff
from homr.simple_logging import eprint
from homr.transformer.vocabulary import EncodedSymbol, nonote
from homr.type_definitions import NDArray

logger = logging.getLogger(__name__)

# The crop in staff units: CROP_HALF_WIDTH left and right of the symbol, CROP_ABOVE above
# the top line and CROP_BELOW below the bottom line, at CROP_PX pixels per unit
CROP_PX = 8
CROP_HALF_WIDTH = 3
CROP_ABOVE = 5
CROP_BELOW = 1
CROP_WIDTH = 2 * CROP_HALF_WIDTH * CROP_PX
CROP_HEIGHT = (CROP_ABOVE + 4 + CROP_BELOW) * CROP_PX

# Outputs: numbers as digit slots, right aligned, class 0 is an empty slot
NUMERATOR_DIGITS = 2
COUNT_DIGITS = 3
DIGIT_CLASSES = 11
DENOMINATORS = [0, 1, 2, 4, 8, 16, 32]  # 0: no time signature
READ_DENOMINATORS = (2, 4, 8, 16)
# Probability above which a reading is used
min_probability = 0.6
# About 0.7 per slot across three slots, with a transformer multirest as extra evidence.
MULTIREST_PRIOR_PROBABILITY = 0.35
# Large counts from shifted crops risk many bars of drift, so they require corroboration.
SHIFTED_LARGE_COUNT = 40

script_location = os.path.dirname(os.path.realpath(__file__))
model_name = "numbers_v1.onnx"
model_path = os.path.join(script_location, "number_recognition", model_name)


@dataclass
class StaffLines:
    top: float
    unit: float

    @property
    def bottom(self) -> float:
        return self.top + 4 * self.unit

    @property
    def middle(self) -> float:
        return self.top + 2 * self.unit


def staff_lines(staff: Staff, height: int) -> StaffLines | None:
    """The five lines of the staff closest to the vertical center of the staff image."""
    count = constants.number_of_lines_on_a_staff
    lengths = [len(p.y) for p in staff.grid]
    length = max(set(lengths), key=lengths.count)
    ys = np.median([p.y for p in staff.grid if len(p.y) == length], axis=0)
    groups = [ys[i : i + count] for i in range(0, length, count)]
    group = min(groups, key=lambda g: abs(g.mean() - height / 2))
    return StaffLines(float(group[0]), float(np.median(np.diff(group))))


def _binarize(gray: NDArray) -> NDArray:
    """Ink as 1, background as 0."""
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)


def crop_at(gray: NDArray, x: float, lines: StaffLines) -> NDArray:
    """The model input around x, white outside of the image."""
    scale = CROP_PX / lines.unit
    matrix = np.array(
        [
            [scale, 0, CROP_WIDTH / 2 - x * scale],
            [0, scale, CROP_ABOVE * CROP_PX - lines.top * scale],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        gray,
        matrix,
        (CROP_WIDTH, CROP_HEIGHT),
        flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def down_crop_lines(lines: StaffLines) -> StaffLines:
    return StaffLines(lines.bottom + 2 * lines.unit, lines.unit)


def crop_below_at(gray: NDArray, x: float, lines: StaffLines) -> NDArray:
    """Move the upright digits below a rest above its staff, on crop_at's pixel grid."""
    center = crop_at(gray, x, lines)
    down = crop_at(gray, x, down_crop_lines(lines))
    # In the down crop the real bottom line is at 3u. On Timp-p01 the "24"
    # spans 1–3.25u below it. Copy 0.5–3.75u below to 3.5–0.25u above the top.
    down_bottom = CROP_ABOVE - 2
    start = round((down_bottom + 0.5) * CROP_PX)
    stop = round((down_bottom + 3.75) * CROP_PX)
    dest = round((CROP_ABOVE - 3.5) * CROP_PX)
    crop = np.full_like(center, 255)
    crop[dest : dest + stop - start] = down[start:stop]
    # Include the edges of both outer lines, but no second copy of the digits.
    staff_start = dest + stop - start
    staff_stop = round((CROP_ABOVE + 4.5) * CROP_PX)
    crop[staff_start:staff_stop] = center[staff_start:staff_stop]
    return crop


def decode_digits(probabilities: NDArray) -> tuple[int | None, float]:
    """
    The number of right aligned digit slots (slots x DIGIT_CLASSES) and its probability.
    None if there is no number or the slots don't form one.
    """
    classes = probabilities.argmax(axis=1)
    probability = float(np.prod(probabilities.max(axis=1)))
    digits = [int(c) - 1 for c in classes if c > 0]
    leading_empty = int(np.argmax(classes > 0)) if digits else len(classes)
    # Digits must follow each other without empty slots and the first must not be a 0
    if not digits or len(digits) != len(classes) - leading_empty or digits[0] == 0:
        return None, probability
    return int("".join(str(d) for d in digits)), probability


@dataclass
class Reading:
    numerator: int | None
    denominator: int | None
    count: int | None
    probability_time_signature: float
    probability_count: float


class NumberReader:
    def __init__(self, path: str = model_path) -> None:
        import onnxruntime as ort  # noqa: PLC0415

        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def read(self, crops: list[NDArray]) -> list[Reading]:
        if not crops:
            return []
        batch = np.stack(crops).astype(np.float32)[:, None] / 255
        numerators, denominators, counts = self.session.run(None, {"crops": batch})
        result = []
        for numerator_logits, denominator_logits, count_logits in zip(
            numerators, denominators, counts, strict=True
        ):
            numerator, p_numerator = decode_digits(_softmax(numerator_logits))
            p_denominators = _softmax(denominator_logits[None])[0]
            denominator = DENOMINATORS[int(p_denominators.argmax())] or None
            count, p_count = decode_digits(_softmax(count_logits))
            result.append(
                Reading(
                    numerator,
                    denominator,
                    count,
                    p_numerator * float(p_denominators.max()),
                    p_count,
                )
            )
        return result


def _softmax(logits: NDArray) -> NDArray:
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


_reader: NumberReader | None = None


def _get_reader() -> NumberReader | None:
    global _reader  # noqa: PLW0603
    if _reader is None:
        if not os.path.exists(model_path):
            eprint("Number model is missing, can't read numbers", model_path)
            return None
        _reader = NumberReader()
    return _reader


_BARLINE = re.compile(
    r"(barline|doublebarline|bolddoublebarline|repeatStart|repeatEnd|repeatEndStart)$"
)


def _is_barline(symbol: EncodedSymbol) -> bool:
    return bool(_BARLINE.match(symbol.rhythm))


def _is_timed(symbol: EncodedSymbol) -> bool:
    return symbol.rhythm.startswith(("note", "rest")) and "G" not in symbol.rhythm


def _measures(symbols: list[EncodedSymbol]) -> list[list[int]]:
    """Indices of the symbols per measure, symbols before the first note or rest excluded."""
    measures: list[list[int]] = [[]]
    for i, symbol in enumerate(symbols):
        if _is_barline(symbol):
            if any(_is_timed(symbols[j]) for j in measures[-1]):
                measures.append([])
        else:
            measures[-1].append(i)
    return [m for m in measures if any(_is_timed(symbols[j]) for j in m)]


def _symbol_x(symbol: EncodedSymbol) -> float | None:
    if symbol.coordinates is None:
        return None
    center = np.asarray(symbol.coordinates, dtype=np.float64).reshape(-1)
    if len(center) < 2 or np.isnan(center[0]):  # noqa: PLR2004
        return None
    return float(center[0])


def _staff_extent(gray: NDArray, lines: StaffLines) -> tuple[float, float]:
    """The first and last x at which most staff lines have ink."""
    binary = _binarize(gray)
    rows = [round(lines.top + i * lines.unit) for i in range(5)]
    has_lines = (binary[rows].sum(axis=0) >= 3).astype(np.uint8)  # noqa: PLR2004
    # Ignore short gaps, e.g. where a symbol makes the image lighter
    kernel = np.ones(max(1, round(lines.unit)), np.uint8)
    has_lines = cv2.morphologyEx(has_lines[None], cv2.MORPH_CLOSE, kernel[None])[0]
    xs = np.where(has_lines)[0]
    if len(xs) == 0:
        return 0.0, float(gray.shape[1])
    return float(xs[0]), float(xs[-1])


def _intervals(
    barlines: list[float], lines: StaffLines, extent: tuple[float, float]
) -> list[tuple[float, float]]:
    start, end = extent
    # The first barline may be the line at the start of the system
    bounds = [b for b in barlines if start + 4 * lines.unit < b < end - 2 * lines.unit]
    intervals = list(zip([start, *bounds], [*bounds, end], strict=True))
    return [(a, b) for a, b in intervals if b - a > 2 * lines.unit]


def measure_intervals(
    gray: NDArray,
    lines: StaffLines,
    barlines: list[float],
    measure_count: int,
    starts_with_barline: bool,
) -> tuple[list[tuple[float, float]], bool]:
    """
    The x ranges of the measures and whether they match the measures of the transformer.
    If the staff starts with a barline after the clef, e.g. a repeat, the range before
    it holds no measure.
    """
    intervals = _intervals(sorted(barlines), lines, _staff_extent(gray, lines))
    if starts_with_barline:
        intervals = intervals[1:]
    return intervals, len(intervals) == measure_count


def _measure_bounds(
    measure_no: int,
    x: float | None,
    intervals: list[tuple[float, float]],
    matches_measures: bool,
) -> tuple[float, float] | None:
    """The x range of a measure, by its number or else by the position of its rest."""
    if matches_measures:
        return intervals[measure_no]
    if x is None:
        return None
    for a, b in intervals:
        if a <= x <= b:
            return a, b
    return None


def _measure_length(symbols: list[EncodedSymbol], measure: list[int]) -> Fraction:
    return sum(
        (symbols[i].get_duration().fraction for i in measure if _is_timed(symbols[i])),
        Fraction(0),
    )


def _is_multirest(rhythm: str) -> bool:
    return rhythm.startswith("rest_") and rhythm.endswith("m")


def _full_measure_rest(
    symbols: list[EncodedSymbol], measure: list[int], typical_length: Fraction | None
) -> int | None:
    """
    The index of the longest rest if the measure has only rests and that rest fills it.
    The transformer often reads the bar of a multirest as several rests.
    """
    timed = [i for i in measure if _is_timed(symbols[i])]
    if not timed or not all(symbols[i].rhythm.startswith("rest") for i in timed):
        return None
    multirests = [i for i in timed if _is_multirest(symbols[i].rhythm)]
    if multirests:
        return multirests[0]
    longest = max(timed, key=lambda i: symbols[i].get_duration().fraction)
    rest = symbols[longest]
    # Excludes e.g. a short rest before a repeat sign which splits a measure
    duration = rest.get_duration().fraction
    if duration >= Fraction(1, 2) or (typical_length is not None and duration >= typical_length):
        return longest
    return None


def _content_start(
    symbols: list[EncodedSymbol], measure: list[int], start: float, lines: StaffLines
) -> float:
    """The start of a measure after its clef, key and time signature."""
    xs = [
        x
        for i in measure
        if symbols[i].rhythm.startswith(("clef", "keySignature", "timeSignature"))
        for x in [_symbol_x(symbols[i])]
        if x is not None and x > start
    ]
    return max(xs) + 1.5 * lines.unit if xs else start


def _starts_with_barline(symbols: list[EncodedSymbol]) -> bool:
    for symbol in symbols:
        if _is_timed(symbol):
            return False
        if _is_barline(symbol):
            return True
    return False


def _read_time_signatures(
    gray: NDArray, lines: StaffLines, symbols: list[EncodedSymbol], reader: NumberReader
) -> None:
    time_signatures = [
        (symbol, x)
        for symbol in symbols
        if symbol.rhythm.startswith("timeSignature/")
        for x in [_symbol_x(symbol)]
        if x is not None
    ]
    readings = reader.read([crop_at(gray, x, lines) for _, x in time_signatures])
    for (symbol, _), reading in zip(time_signatures, readings, strict=True):
        denominator = symbol.rhythm.split("/")[1]
        # Both numbers must be read, they win over the transformer's beat type
        if (
            reading.numerator
            and reading.denominator in READ_DENOMINATORS
            and reading.probability_time_signature >= min_probability
        ):
            if str(reading.denominator) != denominator:
                eprint("Beat type", denominator, "replaced by", reading)
            symbol.rhythm = f"timeSignature{reading.numerator}/{reading.denominator}"
        else:
            eprint("Time signature not read", reading, "beat type", denominator)


@dataclass
class _CountCrop:
    position: str
    center: tuple[float, float]
    count: int | None
    probability: float
    image: NDArray | None = field(default=None, repr=False, compare=False)

    def __str__(self) -> str:
        return (
            f"{self.position}(center={self.center}, count={self.count},"
            f" probability={self.probability})"
        )


@dataclass
class _RestCandidate:
    measure_no: int
    index: int
    bounds: tuple[float, float] | None
    content_bounds: tuple[float, float] | None
    use_prior: bool
    x: float | None = None
    crops: list[_CountCrop] = field(default_factory=list)

    def best(self, threshold: float, minimum_count: int = 1) -> _CountCrop | None:
        valid = [
            crop
            for crop in self.crops
            if crop.count is not None
            and crop.count >= minimum_count
            and crop.probability >= threshold
            and (
                crop.count < SHIFTED_LARGE_COUNT
                or crop.position not in ("below", "down", "up")
                or any(
                    other is not crop
                    and other.position != crop.position
                    and other.count == crop.count
                    and other.probability >= threshold
                    for other in self.crops
                )
            )
        ]
        return max(valid, key=lambda crop: crop.probability) if valid else None


def _read_rest_crops(
    reader: NumberReader,
    gray: NDArray,
    candidates: list[_RestCandidate],
    positions: list[tuple[str, StaffLines]],
    keep_images: bool,
) -> None:
    jobs = [
        (candidate, candidate.x, name, lines)
        for candidate in candidates
        if candidate.x is not None
        for name, lines in positions
    ]
    images = [
        crop_below_at(gray, x, lines) if name == "below" else crop_at(gray, x, lines)
        for _, x, name, lines in jobs
    ]
    readings = reader.read(images)
    for (candidate, x, name, lines), image, reading in zip(jobs, images, readings, strict=True):
        y = lines.top + (CROP_HEIGHT / (2 * CROP_PX) - CROP_ABOVE) * lines.unit
        candidate.crops.append(
            _CountCrop(
                name,
                (x, y),
                reading.count,
                reading.probability_count,
                image if keep_images else None,
            )
        )


def _dump_candidate(
    directory: Path, page: str, staff_index: int, rest: _RestCandidate, token: str, decision: str
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    crops = []
    for crop in rest.crops:
        assert crop.image is not None  # noqa: S101
        count = crop.count if crop.count is not None else "none"
        prefix = f"{page}_{staff_index}_{rest.measure_no}"
        filename = f"{prefix}_{crop.position}_{count}_{crop.probability:.6f}.png"
        if not cv2.imwrite(str(directory / filename), crop.image):
            raise OSError(f"Could not write multirest crop {directory / filename}")
        crops.append({
            "position": crop.position,
            "center": crop.center,
            "count": crop.count,
            "probability": crop.probability,
            "file": filename,
        })
    record = {
        "page": page,
        "staff": staff_index,
        "measure": rest.measure_no,
        "bounds": list(map(float, rest.bounds)) if rest.bounds is not None else None,
        "token": token,
        "decision": decision,
        "crops": crops,
    }
    with (directory / "candidates.jsonl").open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(record) + "\n")


def read_numbers(
    gray: NDArray,
    symbols: list[EncodedSymbol],
    staff: Staff,
    *,
    page_path: str = "page",
    staff_index: int = 0,
) -> list[EncodedSymbol]:
    """
    Adds the numerator to time signatures, e.g. timeSignature/4 becomes timeSignature3/4,
    and turns a rest with a number above it into a multi-measure rest, e.g. rest_14m.
    The staff and its bar lines must be in the coordinates of the staff image. Rests of a
    grand staff aren't read, the time signature is the same in both staffs.
    """
    if gray.ndim == 3:  # noqa: PLR2004
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    lines = staff_lines(staff, gray.shape[0])
    if lines is None:
        return symbols
    reader = _get_reader()
    switches = {s.strip() for s in os.getenv("HOMR_MULTIREST_RECOVERY", "").split(",") if s.strip()}
    dump_dir = os.getenv("HOMR_MULTIREST_DUMP")
    if reader is None and not switches and not dump_dir:
        return symbols
    if reader is not None:
        _read_time_signatures(gray, lines, symbols, reader)
    if staff.is_grandstaff:
        return symbols
    measures = _measures(symbols)
    barlines = [s.center[0] for s in staff.symbols if isinstance(s, BarLine)]
    intervals, matches_measures = measure_intervals(
        gray, lines, barlines, len(measures), _starts_with_barline(symbols)
    )
    lengths = [
        _measure_length(symbols, m) for m in measures if sum(_is_timed(symbols[i]) for i in m) > 1
    ]
    typical_length = sorted(lengths)[len(lengths) // 2] if lengths else None
    rests = []
    for measure_no, measure in enumerate(measures):
        index = _full_measure_rest(symbols, measure, typical_length)
        if index is None:
            continue
        bounds = _measure_bounds(measure_no, _symbol_x(symbols[index]), intervals, matches_measures)
        content_bounds = None
        if bounds is not None:
            content_bounds = (_content_start(symbols, measure, bounds[0], lines), bounds[1])
        use_prior = "prior" in switches and _is_multirest(symbols[index].rhythm)
        rests.append(_RestCandidate(measure_no, index, bounds, content_bounds, use_prior))

    bounds_counts = Counter(rest.bounds for rest in rests)
    # The original reader checked uniqueness after excluding the clef/key/time signature.
    content_counts = Counter(rest.content_bounds for rest in rests)
    for rest in rests:
        bounds = rest.content_bounds
        if bounds is not None and (matches_measures or content_counts[bounds] == 1):
            rest.x = (bounds[0] + bounds[1]) / 2
        elif "restx" in switches:
            # Only where the measure centre can't be used: the bounds are missing, or shared
            # without bar lines that match the measures. Where they match, the centre is
            # reliable and the rest's own x is not.
            x = _symbol_x(symbols[rest.index])
            if x is not None and 0 <= x < gray.shape[1]:
                rest.x = x

    if reader is not None:
        _read_rest_crops(reader, gray, rests, [("center", lines)], keep_images=bool(dump_dir))
    if reader is not None and switches.intersection({"below", "crops"}):
        retry = [rest for rest in rests if rest.best(min_probability) is None]
        if "below" in switches:
            _read_rest_crops(reader, gray, retry, [("below", lines)], keep_images=bool(dump_dir))
            retry = [
                rest
                for rest in retry
                if rest.best(min_probability, 2 if rest.use_prior else 1) is None
            ]
        if "crops" in switches:
            down = down_crop_lines(lines)
            up = StaffLines(lines.top - 2 * lines.unit, lines.unit)
            _read_rest_crops(
                reader, gray, retry, [("down", down), ("up", up)], keep_images=bool(dump_dir)
            )

    dropped: set[int] = set()
    kept_centers: dict[tuple[tuple[float, float], int], list[float]] = defaultdict(list)
    for rest in rests:
        symbol = symbols[rest.index]
        token = symbol.rhythm
        multirest = _is_multirest(token)
        threshold = MULTIREST_PRIOR_PROBABILITY if rest.use_prior else min_probability
        minimum_count = 2 if rest.use_prior else 1
        best = rest.best(threshold, minimum_count)
        number = best.count if best else None
        decision = "unchanged"
        duplicate = False
        if (
            "dedupe" in switches
            and rest.bounds is not None
            and bounds_counts[rest.bounds] > 1
            and best is not None
            and number is not None
        ):
            centers = kept_centers[rest.bounds, number]
            x = best.center[0]
            duplicate = any(abs(x - kept) < CROP_HALF_WIDTH * lines.unit for kept in centers)
            if not duplicate:
                centers.append(x)
        if reader is None:
            decision = "unchanged (number model missing)"
        elif duplicate:
            decision = "unchanged (duplicate)"
        elif number is not None or multirest:
            if number is None:
                eprint("Multirest without number in measure", rest.measure_no)
                number = 1
            eprint("Rest with number", number, "in measure", rest.measure_no)
            dropped.update(
                i
                for i in measures[rest.measure_no]
                if i != rest.index and symbols[i].rhythm.startswith(("rest", "chord"))
            )
            if number == 1:
                symbol.rhythm = "measureRest"
                symbol.pitch = symbol.lift = symbol.articulation = symbol.slur = nonote
            else:
                symbol.rhythm = f"rest_{number}m"
            source = best.position if best else "one-bar fallback"
            decision = f"{symbol.rhythm} ({source})"
        if dump_dir:
            _dump_candidate(
                Path(dump_dir), Path(page_path).stem, staff_index, rest, token, decision
            )
        crops = ", ".join(str(crop) for crop in rest.crops)
        message = (
            f"multirest-candidate measure={rest.measure_no} token={token} bounds={rest.bounds}"
            f" unique={rest.bounds is not None and bounds_counts[rest.bounds] == 1}"
            f" crops=[{crops}] decision={decision}"
        )
        logger.debug(message)
        if switches:
            eprint(message)
    return [symbol for i, symbol in enumerate(symbols) if i not in dropped]
