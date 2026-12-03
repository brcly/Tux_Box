use super::*;

#[test]
fn rumble_parameters_match_the_sdk_layout() {
    // GameInputRumbleParams: four floats, low and high frequency first.
    assert_eq!(std::mem::size_of::<Rumble>(), 16);
    assert_eq!(std::mem::align_of::<Rumble>(), 4);
    assert_eq!(std::mem::offset_of!(Rumble, high_frequency), 4);
    assert_eq!(std::mem::offset_of!(Rumble, right_trigger), 12);
}

#[test]
fn rumble_drives_the_xinput_motors() {
    let speeds = |low, high| {
        let v = vibration(Some(&Rumble {
            low_frequency: low,
            high_frequency: high,
            left_trigger: 1.0,
            right_trigger: 1.0,
        }));
        (v.wLeftMotorSpeed, v.wRightMotorSpeed)
    };
    assert_eq!(speeds(1.0, 0.0), (65535, 0));
    assert_eq!(speeds(0.0, 1.0), (0, 65535));
    assert_eq!(speeds(0.5, 0.25), (32768, 16384));
    assert_eq!(speeds(2.0, -1.0), (65535, 0), "clamped");
    assert_eq!(speeds(f32::NAN, f32::INFINITY), (0, 0), "not finite");
    let stop = vibration(None);
    assert_eq!((stop.wLeftMotorSpeed, stop.wRightMotorSpeed), (0, 0));
}
