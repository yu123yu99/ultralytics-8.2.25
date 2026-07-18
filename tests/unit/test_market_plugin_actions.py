from yolov8.gui.widgets.market_plugin_actions import MarketPluginActionDispatcher


class _ControlBar:
    def __init__(self):
        self.running = False

    def request_start(self):
        if self.running:
            return False
        self.running = True
        return True

    def request_stop(self):
        if not self.running:
            return False
        self.running = False
        return True


class _Window:
    def __init__(self):
        self.control_bar = _ControlBar()
        self.screenshots = 0

    def take_screenshot(self):
        self.screenshots += 1


class _Host:
    def __init__(self):
        self.target = _Window()

    def window(self):
        return self.target


def test_market_plugin_actions_execute_public_window_commands():
    host = _Host()
    dispatcher = MarketPluginActionDispatcher(host)

    assert dispatcher.dispatch("start_detect").success is True
    assert host.target.control_bar.running is True
    assert dispatcher.dispatch("start_detect").message == "检测已在运行"
    assert dispatcher.dispatch("take_screenshot").success is True
    assert host.target.screenshots == 1
    assert dispatcher.dispatch("stop_detect").success is True
    assert host.target.control_bar.running is False


def test_market_plugin_actions_resolve_longest_voice_keyword():
    mapping = {
        "检测": "start_detect",
        "停止检测": "stop_detect",
    }

    action = MarketPluginActionDispatcher.resolve_voice_action(
        "请 帮我 停止检测", mapping
    )

    assert action == "stop_detect"


def test_market_plugin_actions_reject_unknown_or_unavailable_commands():
    dispatcher = MarketPluginActionDispatcher(_Host())

    assert dispatcher.dispatch("mute_alarm").success is False

    class _EmptyHost:
        @staticmethod
        def window():
            return object()

    unavailable = MarketPluginActionDispatcher(_EmptyHost())
    assert unavailable.dispatch("start_detect").success is False
    assert unavailable.dispatch("take_screenshot").success is False
