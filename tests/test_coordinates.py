import pytest
from omega_steer.coordinates import FRAMES, SIH_XML, validate_coordinates


def test_sih_requires_exact_asset_and_frames():
    contract = dict(xml_sha256=SIH_XML, **FRAMES)
    validate_coordinates('sih2300', contract, SIH_XML)
    for key in contract:
        invalid = dict(contract)
        invalid.pop(key)
        with pytest.raises(ValueError):
            validate_coordinates('sih2300', invalid, SIH_XML)
    with pytest.raises(ValueError):
        validate_coordinates('sih2300', contract, 'old-xml')
    validate_coordinates('g1', {}, 'unchanged-physical-model')


def test_previous_common_root_asset_is_not_silently_relabelled():
    old = "82e66fda431d5b7ddc732bbd99c7ecef932b06afcca8a0b08b21ef342e38cea9"
    with pytest.raises(ValueError):
        validate_coordinates('sih2300', dict(xml_sha256=old, **FRAMES), old)
    with pytest.raises(ValueError):
        validate_coordinates('sih2300', dict(xml_sha256=old, **FRAMES), SIH_XML)
