# ruff: noqa: S101

import io
import json
import os
import unittest
from collections.abc import Sequence
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import cv2
import numpy as np

from homr.bounding_boxes import RotatedBoundingBox
from homr.model import BarLine, Staff, StaffPoint
from homr.number_recognition import (
    CROP_HEIGHT,
    CROP_WIDTH,
    DIGIT_CLASSES,
    Reading,
    StaffLines,
    _full_measure_rest,
    _measures,
    crop_at,
    crop_below_at,
    decode_digits,
    measure_intervals,
    read_numbers,
    staff_lines,
)
from homr.transformer.vocabulary import EncodedSymbol


def _staff_image(barlines: list[int]) -> np.ndarray:
    """A staff with unit size 12, the top line at 100 and the given barlines."""
    image = np.full((256, 1000), 255, np.uint8)
    for i in range(5):
        cv2.line(image, (40, 100 + 12 * i), (960, 100 + 12 * i), 0, 1)
    for x in barlines:
        cv2.line(image, (x, 100), (x, 148), 0, 2)
    return image


def _staff(barlines: list[int], tops: tuple[int, ...] = (100,)) -> Staff:
    """The staff of _staff_image, with the given barlines."""
    grid = [
        StaffPoint(x, [top + 12.0 * i for top in tops for i in range(5)], 0)
        for x in range(40, 961, 10)
    ]
    staff = Staff(grid)
    for x in barlines:
        box = RotatedBoundingBox(((x, 124), (2, 48), 0), np.zeros((0, 1, 2), np.int32))
        staff.add_symbol(BarLine(box))
    return staff


def _symbols(rhythms: str) -> list[EncodedSymbol]:
    return [EncodedSymbol(r) for r in rhythms.split()]


def _reader(reading: Reading) -> mock.Mock:
    """A reader which reads the same for every crop."""
    reader = mock.Mock()
    reader.read.side_effect = lambda crops: [reading] * len(crops)
    return reader


@mock.patch.dict(os.environ, HOMR_MULTIREST_RECOVERY="", HOMR_MULTIREST_DUMP="")
class TestNumberRecognition(unittest.TestCase):
    def test_staff_lines(self) -> None:
        lines = staff_lines(_staff([]), 256)
        assert lines is not None
        self.assertEqual((lines.top, lines.unit), (100, 12))

    def test_staff_lines_of_a_grand_staff_are_closest_to_the_center(self) -> None:
        lines = staff_lines(_staff([], tops=(20, 100)), 256)
        assert lines is not None
        self.assertEqual(lines.top, 100)

    def test_measure_intervals(self) -> None:
        image = _staff_image([300, 600, 959])
        lines = staff_lines(_staff([]), image.shape[0])
        assert lines is not None
        intervals, matches = measure_intervals(
            image, lines, [600, 300, 959], 3, starts_with_barline=False
        )
        self.assertTrue(matches)
        self.assertEqual([round(a / 10) for a, _ in intervals], [4, 30, 60])

    def test_measures_ignore_barlines_before_the_first_note(self) -> None:
        symbols = _symbols("clef_G2 repeatStart rest_2 barline note_4 note_4 barline rest_2")
        self.assertEqual(_measures(symbols), [[0, 2], [4, 5], [7]])

    def test_full_measure_rest(self) -> None:
        symbols = _symbols("rest_2 barline rest_8 barline note_4 chord note_4")
        measures = _measures(symbols)
        self.assertEqual(_full_measure_rest(symbols, measures[0], None), 0)
        # A short rest, e.g. the part of a measure before a repeat sign
        self.assertIsNone(_full_measure_rest(symbols, measures[1], None))
        self.assertIsNone(_full_measure_rest(symbols, measures[2], None))

    def test_misread_multirest_bar_is_a_full_measure_rest(self) -> None:
        symbols = _symbols("rest_8 chord rest_2 barline rest_2 note_4")
        measures = _measures(symbols)
        self.assertEqual(_full_measure_rest(symbols, measures[0], None), 2)
        self.assertIsNone(_full_measure_rest(symbols, measures[1], None))

    def test_numbered_rest_drops_the_other_rests_of_its_measure(self) -> None:
        symbols = _symbols("clef_G2 rest_2 chord rest_8 barline note_4 note_4 barline")
        sevens = _reader(Reading(None, None, 7, 0.9, 0.9))
        with mock.patch("homr.number_recognition._get_reader", return_value=sevens):
            result = read_numbers(_staff_image([500, 959]), symbols, _staff([500, 959]))
        self.assertEqual([s.rhythm for s in result][:3], ["clef_G2", "rest_7m", "barline"])

    def test_decode_digits(self) -> None:
        def slots(*classes: int) -> np.ndarray:
            return np.eye(DIGIT_CLASSES)[list(classes)]

        self.assertEqual(decode_digits(slots(0, 4))[0], 3)
        self.assertEqual(decode_digits(slots(2, 3))[0], 12)
        self.assertEqual(decode_digits(slots(0, 2, 1))[0], 10)
        self.assertIsNone(decode_digits(slots(0, 0))[0])
        # A gap or a leading zero is no number
        self.assertIsNone(decode_digits(slots(2, 0, 3))[0])
        self.assertIsNone(decode_digits(slots(1, 4))[0])

    def test_crop_at_puts_the_staff_at_a_fixed_place(self) -> None:
        image = _staff_image([])
        lines = staff_lines(_staff([]), image.shape[0])
        assert lines is not None
        crop = crop_at(image, 500, lines)
        self.assertEqual(crop.shape, (CROP_HEIGHT, CROP_WIDTH))
        rows = np.where((crop < 128).mean(axis=1) > 0.9)[0]  # noqa: PLR2004
        # The top line is 5 units, the bottom line 9 units below the top of the crop
        self.assertEqual([rows.min(), rows.max()], [40, 72])

    def test_time_signature_gets_numerator(self) -> None:
        symbols = _symbols("clef_G2 timeSignature/4 note_4 barline")
        symbols[1].coordinates = (100.0, 124.0)
        reader = _reader(Reading(3, 4, None, 0.9, 0.9))
        with mock.patch("homr.number_recognition._get_reader", return_value=reader):
            result = read_numbers(_staff_image([959]), symbols, _staff([959]))
        self.assertEqual(result[1].rhythm, "timeSignature3/4")

    def test_below_crop_transplants_upright_pixels_and_preserves_the_staff(self) -> None:
        # With one staff space = 8 px the warp is an integer translation. The
        # left half is off-page and the donor band runs off the bottom as well.
        lines = StaffLines(40, 8)
        gray = np.full((96, 40), 255, np.uint8)
        gray[:36] = 75  # text above the staff must disappear
        gray[40:73:8] = 90
        gray[54:59, 3:20] = 0  # the rest bar
        gray[76:] = np.arange(20, dtype=np.uint8)[:, None] + np.arange(40, dtype=np.uint8)
        below = crop_below_at(gray, 0, lines)
        center = crop_at(gray, 0, lines)
        expected = np.full_like(center, 255)
        expected[12:32, 24:] = gray[76:96, :24]
        expected[38:76] = center[38:76]
        np.testing.assert_array_equal(below, expected)

    def test_multirest_without_number_lasts_one_measure(self) -> None:
        symbols = _symbols("clef_G2 rest_4m barline note_4 note_4 barline")
        no_digits = _reader(Reading(None, None, None, 0.9, 0.9))
        with mock.patch("homr.number_recognition._get_reader", return_value=no_digits):
            result = read_numbers(_staff_image([500, 959]), symbols, _staff([500, 959]))
        self.assertEqual(result[1].rhythm, "measureRest")

    def test_rests_pointing_to_the_same_measure_get_no_number(self) -> None:
        # Two barline intervals for three measures: the rests are placed by attention
        image = _staff_image([500, 959])
        fives = _reader(Reading(None, None, 5, 0.9, 0.9))

        def read(attention_x: list[float]) -> list[str]:
            symbols = _symbols("clef_G2 rest_1 barline rest_1 barline note_4 note_4 barline")
            for index, x in zip([1, 3], attention_x, strict=True):
                symbols[index].coordinates = (x, 120.0)
            with mock.patch("homr.number_recognition._get_reader", return_value=fives):
                return [s.rhythm for s in read_numbers(image, symbols, _staff([500, 959]))]

        self.assertEqual(read([200, 700])[1], "rest_5m")
        self.assertEqual(read([200, 300])[1:4:2], ["rest_1", "rest_1"])


@mock.patch.dict(os.environ, HOMR_MULTIREST_DUMP="")
class TestMultirestRecovery(unittest.TestCase):
    def read(
        self,
        switches: str | None,
        symbols: list[EncodedSymbol],
        counts: Sequence[tuple[int | None, float]],
        barlines: tuple[int, ...] = (),
    ) -> list[str]:
        # Consume one scripted result per actual crop, regardless of batching.
        results = iter(Reading(None, None, count, 0.0, p) for count, p in counts)
        reader = mock.Mock()

        def read_crops(crops: list[np.ndarray]) -> list[Reading]:
            return [next(results) for _ in crops]

        reader.read.side_effect = read_crops
        log = io.StringIO()
        with (
            mock.patch.dict(os.environ),
            mock.patch("homr.number_recognition._get_reader", return_value=reader),
            mock.patch("homr.number_recognition.crop_at", wraps=crop_at) as crop,
            redirect_stderr(log),
        ):
            if switches is None:
                os.environ.pop("HOMR_MULTIREST_RECOVERY", None)
            else:
                os.environ["HOMR_MULTIREST_RECOVERY"] = switches
            output = read_numbers(
                _staff_image(list(barlines)),
                symbols,
                _staff(list(barlines)),
                page_path="pages/library__p03.jpg",
                staff_index=5,
            )
        self.batches = [call.args[0] for call in reader.read.call_args_list]
        self.centers = [(call.args[1], call.args[2].top) for call in crop.call_args_list]
        self.logs = [line for line in log.getvalue().splitlines() if "multirest-candidate" in line]
        return [s.rhythm for s in output]

    def test_dump_preserves_reads_and_writes_the_exact_crops(self) -> None:
        def run() -> list[str]:
            symbols = _symbols("rest_1 barline rest_2m barline rest_2m")
            symbols[0].coordinates = (200, 120)
            symbols[2].coordinates = (350, 120)
            return self.read(
                "crops,restx,prior", symbols, [(4, 0.9), (None, 0.8), (5, 0.7), (15, 0.4)]
            )

        with mock.patch("homr.number_recognition._dump_candidate") as dump:
            os.environ.pop("HOMR_MULTIREST_DUMP")
            baseline = run()
            dump.assert_not_called()
        batches, logs = self.batches, self.logs
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "dump"
            os.environ["HOMR_MULTIREST_DUMP"] = str(directory)
            self.assertEqual(run(), baseline)
            self.assertEqual(self.logs, logs)
            for before, after in zip(batches, self.batches, strict=True):
                np.testing.assert_array_equal(before, after)
            records = [
                json.loads(line)
                for line in (directory / "candidates.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["measure"] for r in records], [0, 1, 2])
            self.assertEqual([r["token"] for r in records], ["rest_1", "rest_2m", "rest_2m"])
            self.assertEqual(
                [r["decision"] for r in records],
                ["rest_4m (center)", "rest_5m (down)", "measureRest (one-bar fallback)"],
            )
            self.assertIsNotNone(records[0]["bounds"])
            self.assertEqual(records[0]["bounds"], records[1]["bounds"])
            self.assertIsNone(records[2]["bounds"])
            self.assertEqual(records[2]["crops"], [])
            self.assertTrue(all((r["page"], r["staff"]) == ("library__p03", 5) for r in records))
            self.assertEqual([len(r["crops"]) for r in records], [1, 3, 0])
            filenames = [
                "library__p03_5_0_center_4_0.900000.png",
                "library__p03_5_1_center_none_0.800000.png",
                "library__p03_5_1_down_5_0.700000.png",
                "library__p03_5_1_up_15_0.400000.png",
            ]
            crops = [crop for record in records for crop in record["crops"]]
            self.assertEqual([crop["file"] for crop in crops], filenames)
            self.assertCountEqual([path.name for path in directory.glob("*.png")], filenames)
            for filename, image in zip(filenames, [*batches[1], *batches[2]], strict=True):
                saved = cv2.imread(str(directory / filename), cv2.IMREAD_UNCHANGED)
                np.testing.assert_array_equal(saved, image)

    def test_empty_and_unset_keep_the_one_bar_fallback(self) -> None:
        for switches in (None, ""):
            with self.subTest(switches=switches):
                result = self.read(switches, _symbols("rest_2m"), [(20, 0.59)])
                self.assertEqual(result, ["measureRest"])
                self.assertEqual(len(self.centers), 1)
                self.assertEqual(self.logs, [])

    def test_vertical_crops_try_both_directions_and_take_the_best_count(self) -> None:
        for down, up, expected in ((0.90, 0.65, 27), (0.60, 0.85, 14)):
            with self.subTest(down=down, up=up):
                counts = [(None, 0.99), (27, down), (14, up)]
                result = self.read("crops", _symbols("rest_2m"), counts)
                self.assertEqual(result, [f"rest_{expected}m"])
                x = self.centers[0][0]
                self.assertEqual(self.centers[:3], [(x, 100), (x, 172), (x, 76)])
                self.assertEqual(len(self.logs), 1)
                for count, probability in counts:
                    self.assertIn(f"count={count}, probability={probability}", self.logs[0])
                for center in self.centers:
                    self.assertIn(f"center={center}", self.logs[0])

    def test_only_candidates_below_the_standard_threshold_are_retried(self) -> None:
        symbols = _symbols("rest_2m barline rest_2m")
        counts = [(8, 0.60), (2, 0.36), (12, 0.81), (None, 0.98)]
        result = self.read("crops,restx,prior", symbols, counts, (500,))
        self.assertEqual(result, ["rest_8m", "barline", "rest_12m"])
        self.assertEqual(len(self.logs), 2)
        self.assertIn("decision=rest_12m (down)", self.logs[1])

    def test_prior_only_lowers_threshold_for_a_transformer_multirest(self) -> None:
        symbols = _symbols("rest_2m barline rest_1 barline rest_2m")
        result = self.read("prior", symbols, [(24, 0.35), (24, 0.59), (20, 0.349)], (300, 600))
        self.assertEqual(result, ["rest_24m", "barline", "rest_1", "barline", "measureRest"])
        self.assertEqual(len(self.logs), 3)
        self.assertIn("decision=rest_24m (center)", self.logs[0])

    def test_below_retries_before_down_and_preserves_successful_centers(self) -> None:
        symbols = _symbols("rest_1 barline rest_1 barline rest_1")
        counts = [(6, 0.9), (None, 1), (None, 1), (24, 0.8), (None, 1), (12, 0.7), (None, 1)]
        result = self.read("crops,below", symbols, counts, (300, 600))
        self.assertEqual(result[::2], ["rest_6m", "rest_24m", "rest_12m"])
        self.assertEqual([len(batch) for batch in self.batches], [0, 3, 2, 2])
        self.assertIn("decision=rest_24m (below)", self.logs[1])
        self.assertIn("decision=rest_12m (down)", self.logs[2])

    def test_below_alone_uses_the_prior(self) -> None:
        self.assertEqual(
            self.read("below,prior", _symbols("rest_2m"), [(None, 1), (12, 0.4)]),
            ["rest_12m"],
        )

    def test_reader_receives_below_staff_ink_above_the_original_staff(self) -> None:
        image = _staff_image([])
        image[160:182, 487:513] = 0
        reader = mock.Mock()
        reader.read.side_effect = [
            [],
            [Reading(None, None, None, 0, 1)],
            [Reading(None, None, 24, 0, 1)],
        ]
        with (
            mock.patch.dict(os.environ, HOMR_MULTIREST_RECOVERY="below"),
            mock.patch("homr.number_recognition._get_reader", return_value=reader),
        ):
            result = read_numbers(image, _symbols("rest_1"), _staff([]))
        self.assertEqual(result[0].rhythm, "rest_24m")
        center, below = [call.args[0][0] for call in reader.read.call_args_list[1:]]
        self.assertEqual(center[20, 24], 255)
        self.assertEqual(below[20, 24], 0)
        np.testing.assert_array_equal(below[40:73], center[40:73])

    def test_below_one_cannot_block_a_valid_down_read_with_prior(self) -> None:
        result = self.read(
            "below,crops,prior", _symbols("rest_2m"), [(None, 1), (1, 0.99), (12, 0.7), (None, 1)]
        )
        self.assertEqual(result, ["rest_12m"])

    def test_restx_reads_shared_bounds_at_each_rests_own_x(self) -> None:
        symbols = _symbols("rest_2m barline rest_2m")
        symbols[0].coordinates = (200.0, 120.0)
        symbols[2].coordinates = (350.0, 120.0)
        result = self.read("restx", symbols, [(8, 0.8), (9, 0.8)])
        self.assertEqual(result, ["rest_8m", "barline", "rest_9m"])
        self.assertEqual(self.centers, [(200, 100), (350, 100)])

    def test_restx_keeps_the_measure_centers_that_main_reads(self) -> None:
        # The clef moves the first measure's content start, so the content bounds are unique
        # and main reads both rests at their measure centres. restx must not replace those
        # reads: on a real page the own-x crop missed a count that the centre crop read.
        for switches in ("", "restx"):
            with self.subTest(switches=switches):
                symbols = _symbols("clef_G2 rest_2m barline rest_2m")
                for symbol, x in zip(
                    (symbols[0], symbols[1], symbols[3]), (100, 200, 350), strict=True
                ):
                    symbol.coordinates = (x, 120)
                self.read(switches, symbols, [(2, 0.8), (4, 0.9)])
                self.assertGreater(self.centers[0][0], self.centers[1][0])
                self.assertGreater(self.centers[1][0], 350)

    def test_restx_missing_bounds_requires_a_usable_rest_coordinate(self) -> None:
        # x=20 is in the staff image margin, outside all detected measure intervals.
        for x in (20.0, None, float("nan"), float("inf"), -20.0):
            with self.subTest(x=x):
                symbols = _symbols("rest_2m barline note_4")
                if x is not None:
                    symbols[0].coordinates = (x, 120.0)
                counts = [(20, 0.7)] if x == 20 else []
                result = self.read("restx", symbols, counts)
                self.assertEqual(result[0], "rest_20m" if counts else "measureRest")
                self.assertEqual(self.centers, [(20, 100)] if counts else [])
                self.assertIn("bounds=None unique=False", self.logs[0])

    def test_numbered_played_figures_are_never_cropped(self) -> None:
        symbols = _symbols("rest_2m note_4 chord note_4 barline " + "note_8 barline " * 12)
        original = [s.rhythm for s in symbols]
        result = self.read("crops,restx,prior", symbols, [])
        self.assertEqual(result, original)
        self.assertEqual(self.centers, [])
        self.assertEqual(self.logs, [])

    def test_overlapping_equal_counts_can_belong_to_distinct_measures(self) -> None:
        # Two narrow barline intervals have centers less than one crop width apart.
        symbols = _symbols("note_4 barline rest_2m barline rest_2m barline note_4")
        result = self.read("crops,restx,prior", symbols, [(7, 0.8), (7, 0.8)], (400, 450, 500))
        self.assertEqual(self.centers, [(425, 100), (475, 100)])
        self.assertEqual(
            result, ["note_4", "barline", "rest_7m", "barline", "rest_7m", "barline", "note_4"]
        )

    def test_dedupe_preserves_every_symbol_of_duplicate_measures(self) -> None:
        for switches in ("restx", "restx,dedupe"):
            with self.subTest(switches=switches):
                symbols = _symbols("rest_1 barline rest_2m chord rest_8 barline rest_1")
                for index, x in [(0, 475), (2, 470), (6, 476)]:
                    symbols[index].coordinates = (x, 120)
                result = self.read(switches, symbols, [(4, 0.94), (4, 0.89), (4, 0.96)])
                if "dedupe" in switches:
                    self.assertEqual(
                        result,
                        ["rest_4m", "barline", "rest_2m", "chord", "rest_8", "barline", "rest_1"],
                    )
                    self.assertIn("decision=unchanged (duplicate)", self.logs[2])
                else:
                    self.assertEqual(
                        result, ["rest_4m", "barline", "rest_4m", "barline", "rest_4m"]
                    )

    def test_dedupe_requires_the_same_count_and_strictly_more_than_half_overlap(self) -> None:
        # Full crop width is 72 page pixels. Only retained windows participate,
        # so the rejected window at 235 cannot suppress the one at 236.
        symbols = _symbols("rest_1 barline " * 5 + "rest_1")
        for symbol, x in zip(symbols[::2], (200, 201, 235, 236, 276, 350), strict=True):
            symbol.coordinates = (x, 120)
        result = self.read("restx,dedupe", symbols, [(n, 0.9) for n in (4, 6, 4, 4, 4, 4)])
        self.assertEqual(
            result[::2], ["rest_4m", "rest_6m", "rest_1", "rest_4m", "rest_4m", "rest_4m"]
        )

    def test_dedupe_keeps_equal_counts_in_separate_or_missing_intervals(self) -> None:
        # Centers 428 and 456 overlap by 44 of 72 pixels, but a barline separates them.
        symbols = _symbols("note_4 barline rest_1 barline rest_1 barline note_4")
        result = self.read("dedupe", symbols, [(4, 0.9)] * 2, (414, 442, 470))
        self.assertEqual(result[2:5:2], ["rest_4m", "rest_4m"])

        symbols = _symbols("rest_1 barline rest_1")
        symbols[0].coordinates, symbols[2].coordinates = (10, 120), (15, 120)
        result = self.read("restx,dedupe", symbols, [(4, 0.9)] * 2)
        self.assertEqual(result[::2], ["rest_4m", "rest_4m"])

    def test_without_a_reader_candidates_are_logged_and_tokens_preserved(self) -> None:
        symbols = _symbols("timeSignature/4 rest_2m barline rest_1")
        original = [s.rhythm for s in symbols]
        symbols[0].coordinates = (100, 124)
        log = io.StringIO()
        with (
            mock.patch("homr.number_recognition._get_reader", return_value=None),
            redirect_stderr(log),
        ):
            output = read_numbers(_staff_image([500]), symbols, _staff([500]))
        self.assertEqual([s.rhythm for s in output], original)
        self.assertEqual(log.getvalue(), "")

    def test_prior_accepts_one_weak_read_and_requires_count_at_least_two(self) -> None:
        result = self.read("prior", _symbols("rest_2m"), [(24, 0.4)])
        self.assertEqual(result, ["rest_24m"])
        for count in (0, 1):
            with self.subTest(count=count):
                result = self.read("prior", _symbols("rest_2m"), [(count, 0.59)])
                self.assertEqual(result, ["measureRest"])

    def test_shifted_large_count_requires_agreement_but_center_is_allowed(self) -> None:
        rejected = self.read("crops", _symbols("rest_2m"), [(None, 0.99), (57, 0.95), (None, 0.1)])
        self.assertEqual(rejected, ["measureRest"])
        accepted = self.read("crops", _symbols("rest_2m"), [(None, 0.99), (57, 0.95), (57, 0.8)])
        self.assertEqual(accepted, ["rest_57m"])
        center = self.read("crops", _symbols("rest_2m"), [(40, 0.95)])
        self.assertEqual(center, ["rest_40m"])

    def test_filtering_rejects_invalid_winner_then_selects_next_valid_crop(self) -> None:
        result = self.read("crops", _symbols("rest_2m"), [(None, 0.1), (57, 0.85), (12, 0.70)])
        self.assertEqual(result, ["rest_12m"])

        result = self.read("prior,crops", _symbols("rest_2m"), [(1, 0.50), (8, 0.45), (None, 0.1)])
        self.assertEqual(result, ["rest_8m"])

    def test_shifted_large_count_corroboration_must_meet_threshold(self) -> None:
        result = self.read("crops", _symbols("rest_2m"), [(57, 0.01), (57, 0.80), (None, 0.1)])
        self.assertEqual(result, ["measureRest"])

        result = self.read("crops", _symbols("rest_2m"), [(57, 0.70), (57, 0.80), (None, 0.1)])
        self.assertEqual(result, ["rest_57m"])
