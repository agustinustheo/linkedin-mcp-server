"""Locale-independent connection-state classification tests."""

from linkedin_mcp_server.linkedin.connection import (
    ActionSignals,
    detect_connection_state,
)


class TestDetectConnectionState:
    @staticmethod
    def _signals(
        invite: bool = False,
        compose_in_root: bool = False,
        edit: bool = False,
        labeled_action: bool = False,
        labeled_anchor: bool = False,
        incoming_row: bool = False,
        connect_control: bool = False,
        pending_control: bool = False,
    ) -> ActionSignals:
        return ActionSignals(
            has_invite_anchor=invite,
            has_compose_anchor_in_action_root=compose_in_root,
            has_edit_intro_anchor=edit,
            has_labeled_action_button=labeled_action,
            has_labeled_action_anchor=labeled_anchor,
            has_incoming_action_row=incoming_row,
            has_connect_control=connect_control,
            has_pending_control=pending_control,
        )

    def test_self_profile(self):
        assert detect_connection_state(self._signals(edit=True)) == "self_profile"

    def test_connectable(self):
        assert detect_connection_state(self._signals(invite=True)) == "connectable"

    def test_already_connected(self):
        assert (
            detect_connection_state(
                self._signals(compose_in_root=True, labeled_action=False)
            )
            == "already_connected"
        )

    def test_follow_only(self):
        assert (
            detect_connection_state(
                self._signals(compose_in_root=True, labeled_action=True)
            )
            == "follow_only"
        )

    def test_pending_via_keyed_pending_control(self):
        assert (
            detect_connection_state(
                self._signals(
                    compose_in_root=True, labeled_anchor=True, pending_control=True
                )
            )
            == "pending"
        )

    def test_labeled_anchor_alone_is_not_pending(self):
        # Regression 2026-12-02: Connect is a labeled <a> now, so a bare
        # labeled anchor is unresolved (caller checks the sent list).
        assert (
            detect_connection_state(
                self._signals(compose_in_root=True, labeled_anchor=True)
            )
            == "unavailable"
        )

    def test_keyed_connect_anchor_is_connectable(self):
        # Rudyansyah-shaped: keyed Connect <a>, Message, labeled More.
        assert (
            detect_connection_state(
                self._signals(
                    compose_in_root=True, labeled_anchor=True, connect_control=True
                )
            )
            == "connectable"
        )

    def test_keyed_connect_beats_a_follow_button(self):
        # Beja-shaped after More opened: Follow button + keyed Connect item.
        assert (
            detect_connection_state(
                self._signals(
                    compose_in_root=True, labeled_action=True, connect_control=True
                )
            )
            == "connectable"
        )

    def test_pending_takes_priority_over_already_connected(self):
        assert (
            detect_connection_state(
                self._signals(compose_in_root=True, pending_control=True)
            )
            == "pending"
        )

    def test_incoming_request_via_structural_row(self):
        assert (
            detect_connection_state(self._signals(incoming_row=True))
            == "incoming_request"
        )

    def test_incoming_structural_beats_pending_misclassification(self):
        assert (
            detect_connection_state(
                self._signals(
                    incoming_row=True,
                    compose_in_root=True,
                    labeled_action=True,
                    labeled_anchor=True,
                )
            )
            == "incoming_request"
        )

    def test_connectable_takes_priority_over_incoming_row(self):
        assert (
            detect_connection_state(self._signals(invite=True, incoming_row=True))
            == "connectable"
        )

    def test_self_profile_takes_priority_over_incoming_row(self):
        assert (
            detect_connection_state(self._signals(edit=True, incoming_row=True))
            == "self_profile"
        )

    def test_unavailable_when_no_signals(self):
        assert detect_connection_state(self._signals()) == "unavailable"

    def test_unavailable_when_compose_missing(self):
        assert (
            detect_connection_state(self._signals(labeled_action=True)) == "unavailable"
        )
