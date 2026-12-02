# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import MagicMock, mock_open, patch
import pytest
from typer.testing import CliRunner
from colab_cli.cli import app
from colab_cli.commands.automation import (
    _parse_propagation_response,
    drive_propagation_failure_message,
)
from colab_cli.commands.automation import show_drive_auth_url
from colab_cli.state import SessionState

runner = CliRunner()


class _FakeResponse:
    """Minimal stand-in for the requests.Response returned by creds.request."""

    def __init__(self, text, status_code=200):
        self.text = text
        self.status_code = status_code


@pytest.fixture
def mock_session():
    return SessionState(
        name="test-session",
        token="test-token",
        url="https://test.url",
        endpoint="e1",
    )


@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_cli_auth(mock_state, mock_runtime_class, mock_session):
    mock_state.get_session.return_value = mock_session
    mock_state.resolve_session.return_value = "test-session"

    mock_runtime = mock_runtime_class.return_value
    mock_runtime.execute_code.return_value = [{"text": "Success"}]

    result = runner.invoke(app, ["auth", "-s", "test-session"])
    assert result.exit_code == 0

    assert mock_session.last_execution[0] == "automation:auth"
    assert mock_session.last_execution[1] is None
    assert mock_session.last_execution[2] is not None
    mock_state.store.add.assert_called_with(mock_session)

    # Verify ColabRuntime was invoked with the correct code
    mock_runtime.execute_code.assert_called_once()
    called_code = mock_runtime.execute_code.call_args[0][0]

    assert "os.environ['USE_AUTH_EPHEM'] = '0'" in called_code
    assert "auth.authenticate_user()" in called_code


@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_cli_install(mock_state, mock_runtime_class, mock_session):
    mock_state.get_session.return_value = mock_session
    mock_state.resolve_session.return_value = "test-session"

    mock_runtime = mock_runtime_class.return_value
    mock_runtime.execute_code.return_value = [{"text": "Installed"}]

    result = runner.invoke(app, ["install", "-s", "test-session", "pandas", "numpy"])
    assert result.exit_code == 0
    assert mock_session.last_execution[0] == "automation:install"
    assert mock_session.last_execution[2] is not None
    mock_state.store.add.assert_called_with(mock_session)

    mock_runtime.execute_code.assert_called_once()
    called_code = mock_runtime.execute_code.call_args[0][0]

    assert "subprocess" in called_code
    assert "pip" in called_code
    assert "pandas" in called_code
    assert "numpy" in called_code


@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_cli_drivemount(mock_state, mock_runtime_class, mock_session):
    mock_state.get_session.return_value = mock_session
    mock_state.resolve_session.return_value = "test-session"

    mock_runtime = mock_runtime_class.return_value
    mock_runtime.execute_code.return_value = [{"text": "Mounted"}]

    result = runner.invoke(app, ["drivemount", "-s", "test-session", "/foo/bar"])
    assert result.exit_code == 0

    # Verify ColabRuntime was invoked with the correct code
    mock_runtime.execute_code.assert_called_once()
    called_code = mock_runtime.execute_code.call_args[0][0]

    assert "drive.mount('/foo/bar')" in called_code
    assert mock_runtime.colab_request_hook is not None
    # Drivemount waits for the user to OAuth in their browser; the kernel
    # goes silent during that wait and the default 10s execute() timeout
    # would raise TimeoutError mid-flow. Insist on a generous timeout
    # (>= 5 minutes) being forwarded to runtime.execute_code.
    _, kwargs = mock_runtime.execute_code.call_args
    assert kwargs.get("timeout") is not None and kwargs["timeout"] >= 300


@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_cli_auth_uses_long_timeout(mock_state, mock_runtime_class, mock_session):
    """`colab auth` walks the user through a paste-the-code flow that
    routinely takes >10s, so it must pass a generous timeout to
    runtime.execute_code or the call will TimeoutError mid-flow."""
    mock_state.get_session.return_value = mock_session
    mock_state.resolve_session.return_value = "test-session"

    mock_runtime = mock_runtime_class.return_value
    mock_runtime.execute_code.return_value = [{"text": "Authenticated"}]

    result = runner.invoke(app, ["auth", "-s", "test-session"])
    assert result.exit_code == 0

    _, kwargs = mock_runtime.execute_code.call_args
    assert kwargs.get("timeout") is not None and kwargs["timeout"] >= 300


def _drive_request(msg_id="m1"):
    return {
        "content": {"request": {"authType": "dfs_ephemeral"}},
        "metadata": {"colab_msg_id": msg_id},
    }


@pytest.mark.parametrize(
    "body",
    [
        '{"success": true, "token": "tok"}',
        'prefix\n{"success": true, "token": "tok"}',
        'rendered\nprefix\n{"success": true, "token": "tok"}',
    ],
)
def test_parse_propagation_response_reads_json(body):
    assert _parse_propagation_response(_FakeResponse(body))["token"] == "tok"


@pytest.mark.parametrize(
    "body",
    ["", "<html><body>400 Bad Request</body></html>", "not json", "null", "[1, 2]"],
)
def test_parse_propagation_response_never_raises(body):
    """Error bodies are often HTML; parsing must degrade to an empty dict."""
    assert _parse_propagation_response(_FakeResponse(body)) == {}


def test_drive_propagation_failure_message_is_actionable():
    message = drive_propagation_failure_message(400, {})

    assert "HTTP 400" in message
    assert "colab whoami" in message
    assert "different Google account" in message
    assert "<html" not in message


def test_drive_propagation_failure_message_includes_server_detail():
    message = drive_propagation_failure_message(403, {"error": "quota exceeded"})

    assert "Server said: quota exceeded" in message


def _invoke_drivemount_and_get_hook(mock_state, mock_runtime_class, mock_session):
    mock_state.get_session.return_value = mock_session
    mock_state.resolve_session.return_value = "test-session"
    mock_runtime = mock_runtime_class.return_value
    mock_runtime.execute_code.return_value = []

    result = runner.invoke(app, ["drivemount", "-s", "test-session"])
    assert result.exit_code == 0
    return mock_runtime.colab_request_hook


@patch("colab_cli.commands.automation.get_credentials")
@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_drivefs_hook_reports_400_without_raw_html(
    mock_state, mock_runtime_class, mock_creds, mock_session, capsys
):
    """The multi-account 400 must not echo HTML or re-prompt for consent."""
    hook = _invoke_drivemount_and_get_hook(mock_state, mock_runtime_class, mock_session)
    mock_creds.return_value.request.side_effect = [
        _FakeResponse('prefix\n{"success": true, "token": "tok"}'),
        _FakeResponse(
            'prefix\n{"success": false, "unauthorized_redirect_uri": "https://auth"}'
        ),
        _FakeResponse("<html><body>400 Bad Request</body></html>", status_code=400),
    ]
    wsclient = MagicMock()
    wsclient.session.msg.return_value = {}

    with patch("builtins.open", mock_open(read_data="\n")):
        hook(_drive_request(), wsclient)

    out = capsys.readouterr().out
    assert "HTTP 400" in out
    assert "colab whoami" in out
    assert "<html" not in out
    # The kernel is unblocked instead of hanging until the 600s timeout.
    wsclient.stdin_channel.send.assert_called_once()
    assert any(
        call.args[1] == "drive_auth_failed"
        for call in mock_state.history.log_event.call_args_list
    )


@patch("colab_cli.commands.automation.get_credentials")
@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_drivefs_hook_does_not_prompt_when_auth_is_not_the_cause(
    mock_state, mock_runtime_class, mock_creds, mock_session, capsys
):
    """A refusal without an auth URL must not claim Drive authorization is needed."""
    hook = _invoke_drivemount_and_get_hook(mock_state, mock_runtime_class, mock_session)
    mock_creds.return_value.request.side_effect = [
        _FakeResponse('prefix\n{"success": true, "token": "tok"}'),
        _FakeResponse('prefix\n{"success": false}'),
    ]
    wsclient = MagicMock()
    wsclient.session.msg.return_value = {}

    hook(_drive_request(), wsclient)

    out = capsys.readouterr().out
    assert "REQUIRED: Google Drive Authorization" not in out
    assert "could not be propagated" in out
    wsclient.stdin_channel.send.assert_called_once()


@patch("colab_cli.commands.automation.get_credentials")
@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_drivefs_hook_reports_token_request_failure(
    mock_state, mock_runtime_class, mock_creds, mock_session, capsys
):
    hook = _invoke_drivemount_and_get_hook(mock_state, mock_runtime_class, mock_session)
    mock_creds.return_value.request.side_effect = [
        _FakeResponse("upstream error", status_code=500)
    ]
    wsclient = MagicMock()
    wsclient.session.msg.return_value = {}

    hook(_drive_request(), wsclient)

    out = capsys.readouterr().out
    assert "HTTP 500" in out
    wsclient.stdin_channel.send.assert_called_once()


@patch("colab_cli.commands.automation.get_credentials")
@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_drivefs_hook_replies_after_successful_propagation(
    mock_state, mock_runtime_class, mock_creds, mock_session, capsys
):
    hook = _invoke_drivemount_and_get_hook(mock_state, mock_runtime_class, mock_session)
    mock_creds.return_value.request.side_effect = [
        _FakeResponse('prefix\n{"success": true, "token": "tok"}'),
        _FakeResponse(
            'prefix\n{"success": false, "unauthorized_redirect_uri": "https://auth"}'
        ),
        _FakeResponse('prefix\n{"success": true}'),
    ]
    wsclient = MagicMock()
    wsclient.session.msg.return_value = {}

    with patch("builtins.open", mock_open(read_data="\n")):
        hook(_drive_request(), wsclient)

    out = capsys.readouterr().out
    assert "Credentials propagated" in out
    wsclient.stdin_channel.send.assert_called_once()


@patch("colab_cli.commands.automation.open_url_in_browser", return_value=True)
def test_show_drive_auth_url_opens_browser(mock_open, capsys):
    """The consent URL is printed and handed to the browser opener."""
    url = "https://accounts.google.com/o/oauth2/v2/auth?state=abc"
    assert show_drive_auth_url(url) is True

    mock_open.assert_called_once_with(url)
    out = capsys.readouterr().out
    assert url in out
    assert "Opened the authorization page" in out


@patch("colab_cli.commands.automation.open_url_in_browser", return_value=False)
def test_show_drive_auth_url_headless_still_prints(mock_open, capsys):
    """With no browser opener the URL must stay on screen for manual use."""
    url = "https://accounts.google.com/o/oauth2/v2/auth?state=abc"
    assert show_drive_auth_url(url) is False

    mock_open.assert_called_once_with(url)
    out = capsys.readouterr().out
    assert url in out
    assert "Opened the authorization page" not in out


def test_validate_rclone_drive_token_accepts_raw_and_wrapped_json():
    from colab_cli.auth import validate_rclone_drive_token

    raw = '{"access_token":"a","refresh_token":"r123","token_type":"Bearer"}'
    assert '"refresh_token":"r123"' in validate_rclone_drive_token(raw)

    wrapped = (
        "Paste the following into your remote machine --->\n"
        f"{raw}\n"
        "<---End paste\n"
    )
    assert '"refresh_token":"r123"' in validate_rclone_drive_token(wrapped)


@pytest.mark.parametrize("bad", ["", "not json", "[]", '{"access_token":"a"}', '{"refresh_token":""}'])
def test_validate_rclone_drive_token_rejects_invalid(bad):
    from colab_cli.auth import validate_rclone_drive_token

    with pytest.raises(ValueError):
        validate_rclone_drive_token(bad)


def test_gdrive_token_keyring_roundtrip():
    import keyring
    from keyring.backend import KeyringBackend
    from colab_cli.auth import (
        clear_gdrive_token,
        get_gdrive_token,
        save_gdrive_token,
    )

    class _MemoryKeyring(KeyringBackend):
        priority = 1
        store = {}

        def get_password(self, service, username):
            return self.store.get((service, username))

        def set_password(self, service, username, password):
            self.store[(service, username)] = password

        def delete_password(self, service, username):
            if (service, username) not in self.store:
                from keyring.errors import PasswordDeleteError

                raise PasswordDeleteError("missing")
            del self.store[(service, username)]

    prev = keyring.get_keyring()
    keyring.set_keyring(_MemoryKeyring())
    try:
        assert get_gdrive_token() is None
        saved = save_gdrive_token('{"refresh_token":"rt-1","access_token":"at-1"}')
        assert '"refresh_token":"rt-1"' in saved
        assert get_gdrive_token() == saved
        assert clear_gdrive_token() is True
        assert get_gdrive_token() is None
        assert clear_gdrive_token() is False
    finally:
        keyring.set_keyring(prev)


@patch("colab_cli.commands.automation.save_gdrive_token")
def test_drivemount_setup_with_token_flag(mock_save):
    token = '{"refresh_token":"rt-xyz","access_token":"at"}'
    mock_save.return_value = token

    result = runner.invoke(app, ["drivemount", "--token", token])
    assert result.exit_code == 0
    mock_save.assert_called_once_with(token)
    assert "saved" in result.output.lower()


@patch("colab_cli.commands.automation.save_gdrive_token")
def test_drivemount_setup_prompts_when_no_token_flag(mock_save):
    token = '{"refresh_token":"rt-prompt"}'
    mock_save.return_value = token

    result = runner.invoke(app, ["drivemount", "--setup"], input=token + "\n")
    assert result.exit_code == 0
    mock_save.assert_called_once_with(token)
    assert 'rclone authorize "drive"' in result.output


@patch("colab_cli.commands.automation.save_gdrive_token", side_effect=ValueError("bad token"))
def test_drivemount_setup_invalid_token_exits_nonzero(mock_save):
    result = runner.invoke(app, ["drivemount", "--token", "not-json"])
    assert result.exit_code == 1
    assert "bad token" in result.output


@patch("colab_cli.commands.automation.clear_gdrive_token", return_value=True)
def test_drivemount_clear_token(mock_clear):
    result = runner.invoke(app, ["drivemount", "--clear-token"])
    assert result.exit_code == 0
    mock_clear.assert_called_once()
    assert "removed" in result.output.lower()


@patch("colab_cli.commands.automation.get_gdrive_token", return_value='{"refresh_token":"secret-rt"}')
@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_drivemount_uses_rclone_when_token_stored(
    mock_state, mock_runtime_class, mock_get_token, mock_session
):
    mock_state.get_session.return_value = mock_session
    mock_state.resolve_session.return_value = "test-session"
    mock_runtime = mock_runtime_class.return_value
    mock_runtime.execute_code.return_value = [{"text": "Mounted"}]

    result = runner.invoke(app, ["drivemount", "-s", "test-session", "/content/drive"])
    assert result.exit_code == 0

    called_code = mock_runtime.execute_code.call_args[0][0]
    _, kwargs = mock_runtime.execute_code.call_args
    assert "rclone" in called_code
    assert "fuse3" in called_code
    assert "secret-rt" in called_code
    assert "--vfs-cache-mode" in called_code
    assert kwargs.get("allow_stdin") is False

    for call in mock_state.history.log_event.call_args_list:
        assert "secret-rt" not in str(call)


@patch("colab_cli.commands.automation.get_gdrive_token", return_value='{"refresh_token":"secret-rt"}')
@patch("colab_cli.commands.automation.ColabRuntime")
@patch("colab_cli.common.state")
def test_drivemount_native_flag_bypasses_rclone_token(
    mock_state, mock_runtime_class, mock_get_token, mock_session
):
    mock_state.get_session.return_value = mock_session
    mock_state.resolve_session.return_value = "test-session"
    mock_runtime = mock_runtime_class.return_value
    mock_runtime.execute_code.return_value = [{"text": "Mounted"}]

    result = runner.invoke(
        app, ["drivemount", "--native", "-s", "test-session", "/content/drive"]
    )
    assert result.exit_code == 0

    called_code = mock_runtime.execute_code.call_args[0][0]
    assert "drive.mount('/content/drive')" in called_code
    mock_get_token.assert_not_called()
