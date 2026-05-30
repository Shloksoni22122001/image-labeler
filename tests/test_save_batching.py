from image_labeler.labeler import PendingSaveTracker


def test_pending_save_tracker_flushes_at_batch_size():
    tracker = PendingSaveTracker(batch_size=3)

    assert tracker.mark_changed() is False
    assert tracker.mark_changed() is False
    assert tracker.mark_changed() is True


def test_pending_save_tracker_resets_after_flush():
    tracker = PendingSaveTracker(batch_size=2)

    tracker.mark_changed()
    tracker.mark_flushed()

    assert tracker.pending_count == 0
    assert tracker.has_pending is False
