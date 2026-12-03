use super::*;

#[test]
fn with_the_keyboard_gamepad_the_title_sees_one_controller_whatever_xinput_does() {
    let none = connected(true, &[false; PORTS]);
    let one = connected(true, &[true, false, false, false]);
    assert!(none[VIRTUAL] && one[VIRTUAL]);
    assert!((2..VIRTUAL).all(|slot| !none[slot] && !one[slot]), "XInput pads merge into the virtual slot");
    assert!(none[0] && none[1], "keyboard and mouse stay connected");
}

#[test]
fn without_it_each_xinput_pad_is_its_own_controller() {
    let pads = connected(false, &[true, false, true, false]);
    assert_eq!(&pads[2..VIRTUAL], &[true, false, true, false]);
    assert!(!pads[VIRTUAL]);
}

#[test]
fn a_pad_whose_reads_fail_briefly_stays_connected_and_released() {
    let mut pressed = Pad::default();
    pressed.buttons = 4;
    let mut missing = None;
    assert!(hold(Some(pressed), false, &mut missing, 0) == Some(pressed));
    assert!(hold(None, true, &mut missing, 100) == Some(Pad::default()), "held, with nothing pressed");
    assert!(hold(None, true, &mut missing, GRACE / 2) == Some(Pad::default()));
    assert!(hold(Some(pressed), true, &mut missing, GRACE) == Some(pressed), "a good read restarts the grace");
    assert!(missing.is_none());
    assert!(hold(None, true, &mut missing, 2 * GRACE) == Some(Pad::default()));
    assert!(hold(None, true, &mut missing, 3 * GRACE + 1).is_none(), "gone after the grace");
    assert!(hold(None, false, &mut missing, 4 * GRACE).is_none(), "an empty port stays empty");
}

// The COM tables come from the C half `build.py` links into the DLL; the
// tests here call no COM method.
#[unsafe(no_mangle)]
static gi_input_table: u8 = 0;
#[unsafe(no_mangle)]
static gi_device_table: u8 = 0;
#[unsafe(no_mangle)]
static gi_reading_table: u8 = 0;

#[test]
fn rumble_reaches_the_xinput_ports_and_the_pad_merged_into_the_virtual_slot() {
    let pads = [false, true, true, false];
    assert_eq!(rumble_port(0, &pads), None, "keyboard");
    assert_eq!(rumble_port(1, &pads), None, "mouse");
    for port in 0..PORTS {
        assert_eq!(rumble_port(port + 2, &pads), Some(port));
    }
    assert_eq!(rumble_port(VIRTUAL, &pads), Some(1), "the first connected pad");
    assert_eq!(rumble_port(VIRTUAL, &[false; PORTS]), None, "keyboard only");
    assert_eq!(rumble_port(DEVICES, &pads), None);
}
