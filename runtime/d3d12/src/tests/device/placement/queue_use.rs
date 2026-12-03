use super::*;
use std::cell::Cell;
use windows::Win32::Foundation::E_NOTIMPL;

#[test]
fn a_batch_behind_a_wait_leaves_its_images_available_to_the_signaling_queue() {
    let images = Images::default();
    let backing = Cell::new(3);
    let read = || {
        assert_eq!(backing.get(), 7);
        Ok(())
    };
    let waiting = || if backing.get() == 7 { Ok(()) } else { Err(windows::core::Error::from_hresult(E_NOTIMPL)) };
    assert_eq!(images.at_head(&[1], waiting, read).unwrap_err().code(), E_NOTIMPL);
    assert!(lock(&images.busy).is_empty());
    images
        .at_head(
            &[1],
            || Ok(()),
            || {
                assert!(lock(&images.busy).contains(&1));
                backing.set(7);
                Ok(())
            },
        )
        .unwrap();
    assert!(images.at_head(&[1], waiting, read).is_ok());
}

#[test]
fn disjoint_queues_can_gather_concurrently_and_a_failed_batch_releases_its_images() {
    let images = Images::default();
    assert!(
        images
            .at_head(
                &[1, 2],
                || Ok(()),
                || {
                    images.at_head(
                        &[3],
                        || Ok(()),
                        || {
                            let held = lock(&images.busy);
                            assert!([1, 2, 3].iter().all(|key| held.contains(key)));
                            Err(windows::core::Error::from_hresult(E_FAIL))
                        },
                    )?;
                    Ok(())
                }
            )
            .is_err()
    );
    assert!(lock(&images.busy).is_empty());
}

#[test]
fn shared_format_views_gather_once_and_publish_through_a_writer() {
    let (reads, writes) = copy_views(
        [(1, "float"), (2, "other"), (1, "normalized")].into_iter(),
        [(1, "integer"), (1, "unsigned")].into_iter(),
        |&(image, _)| image,
    );
    assert_eq!(reads, [(1, "integer"), (2, "other")]);
    assert_eq!(writes, [(1, "integer")]);
}
