"""插件注册表：按名称创建 ASR / LLM / TTS 的实现。"""

STAGES = ("asr", "llm", "tts")

_ENGINES = {stage: {} for stage in STAGES}
_plugins_loaded = False


class RegistryError(ValueError):
    pass


def _load_plugins():
    """导入 engines 包，触发各插件的注册。"""
    global _plugins_loaded
    if not _plugins_loaded:
        import engines  # noqa: F401
        _plugins_loaded = True


def register(stage, name):
    """类装饰器：把一个实现登记到某个阶段。"""
    if stage not in STAGES:
        raise RegistryError(f"未知的阶段 {stage!r}，可选：{', '.join(STAGES)}")
    if name in _ENGINES[stage]:
        raise RegistryError(f"阶段 {stage} 的插件 {name!r} 已被注册")

    def decorator(cls):
        _ENGINES[stage][name] = cls
        return cls

    return decorator


def available(stage):
    """列出某个阶段已注册的插件名称。"""
    _load_plugins()
    return sorted(_ENGINES[stage])


def create(stage, name, opts, dev_id=0):
    """按名称创建插件实例。opts 与插件默认值合并，opts 优先。"""
    _load_plugins()
    if name not in _ENGINES[stage]:
        raise RegistryError(
            f"阶段 {stage} 没有名为 {name!r} 的插件，可用：{', '.join(available(stage))}")
    cls = _ENGINES[stage][name]
    merged = dict(getattr(cls, "defaults", {}))
    merged.update(opts)
    merged.pop("name", None)
    return cls(merged, dev_id)
