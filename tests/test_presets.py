from animal_vision.core.presets import DEFAULT_PRESET_KEY, MAX_CUSTOM_CONES, MIN_CUSTOM_CONES, PRESETS


def test_default_preset_exists():
    assert DEFAULT_PRESET_KEY in PRESETS


def test_all_presets_well_formed():
    assert len(PRESETS) >= 5
    for key, preset in PRESETS.items():
        assert preset.key == key
        assert preset.label
        assert MIN_CUSTOM_CONES <= len(preset.cone_peaks_nm) <= MAX_CUSTOM_CONES + 1  # achromatopsia = 1 cone
        assert all(300.0 <= p <= 700.0 for p in preset.cone_peaks_nm)
        assert preset.description
        assert preset.citation
