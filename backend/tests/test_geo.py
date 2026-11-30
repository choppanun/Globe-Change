import pytest

from globe_change.geo import BBox, InvalidBBoxError, validate_bbox


def test_side_lengths_equator() -> None:
    w, h = BBox(0.0, 0.0, 0.2, 0.2).side_lengths_km()
    assert w == pytest.approx(22.26, abs=0.1) and h == pytest.approx(22.11, abs=0.1)


def test_side_lengths_shrink_with_latitude() -> None:
    w, _ = BBox(5.0, 52.0, 5.2, 52.2).side_lengths_km()
    assert w == pytest.approx(13.7, abs=0.2)


def test_centroid_and_utm() -> None:
    b = BBox(-63.2, -10.0, -62.95, -9.75)
    assert b.centroid() == pytest.approx((-63.075, -9.875))
    assert b.utm_epsg() == 32720  # zone 20 south
    assert BBox(5.2, 52.5, 5.4, 52.7).utm_epsg() == 32631


def test_list_roundtrip() -> None:
    xs = [1.0, 2.0, 3.0, 4.0]
    assert BBox.from_list(xs).as_list() == xs


def test_from_list_rejects_wrong_length() -> None:
    with pytest.raises(InvalidBBoxError):
        BBox.from_list([1.0, 2.0, 3.0])


def test_validate_accepts_small_box() -> None:
    validate_bbox(BBox(-63.2, -10.0, -62.95, -9.75))


def test_validate_rejects_too_large() -> None:
    with pytest.raises(InvalidBBoxError, match="30 km"):
        validate_bbox(BBox(0, 0, 0.5, 0.1))


@pytest.mark.parametrize(
    "b",
    [
        BBox(179.9, 0, -179.9, 0.1),  # antimeridian
        BBox(1, 1, 0, 2),  # min_lon > max_lon
        BBox(0, 1, 1, 0),  # min_lat > max_lat
        BBox(0, 91, 0.1, 91.1),  # latitude out of range
        BBox(0, 0, 0, 0.1),  # zero width
    ],
)
def test_validate_rejects_malformed_and_antimeridian(b: BBox) -> None:
    with pytest.raises(InvalidBBoxError):
        validate_bbox(b)
