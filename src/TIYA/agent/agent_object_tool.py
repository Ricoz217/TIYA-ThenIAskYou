from __future__ import annotations
"""
agent_object_tool.py
对象工具管理器，负责对象工具的对象生命周期管理，以及所有的对象工具 <-> LLM 的转换层
"""
__version__ = "0.1.0"

import time
import inspect
import json
import heapq
import asyncio

from functools import reduce, wraps
from itertools import count
from math import isfinite
from operator import or_
from dataclasses import dataclass
from types import UnionType
from typing import (
    Annotated,
    Callable,
    Awaitable,
    Any,
    Literal,
    TYPE_CHECKING,
    TypedDict,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from TIYA.agent.agent_runtime import task_goal_id
from TIYA.time_id import next_time_id
from TIYA.config import SETTING_CFG
from TIYA.executor import AGENT_EXECUTOR
from TIYA.llm.tool_schema import build_tool_payloads
from TIYA.timer import TIMER, TimeInterval
from TIYA.logger import get_logger
from TIYA.utils import timestamp2text

if TYPE_CHECKING:
    from TIYA.agent.agent_skill import ObjectToolsMethods

_log = get_logger()


def object_class_key(cls: type) -> str:
    """标识对象类，供方法 schema 和执行任务使用。"""
    return f"{cls.__module__}.{cls.__qualname__}"


class ObjectToolError(Exception):
    """所有对象工具错误的基类"""


class ObjectToolRegistrationError(ObjectToolError):
    """对象工具注册信息互相冲突或不完整。"""


class ObjectToolReturnTypeError(ObjectToolError):
    """对象工具返回了既不能托管、也不能发送给 LLM 的值。"""


class ObjectToolProxyNotFoundError(ObjectToolError):
    """找不到对象"""
    def __init__(self, object_id: str):
        self.object_id = object_id
        super().__init__(object_id)

    def __str__(self):
        return f"代理对象 [{self.object_id}] 不存在或已被回收"


class ObjectToolAttributeError(ObjectToolError):
    """属性相关错误"""


@dataclass(frozen=True, slots=True)
class ObjectReturnContract:
    origin_annotation: Any
    exposed_annotation: Any
    declared_object_classes: frozenset[type]
    allowed_runtime_classes: frozenset[type]


@dataclass(slots=True)
class AgentObjectTool:
    skill_name: str
    method_name: str
    origin_method: Callable
    wrapped_method: Callable
    return_contract: ObjectReturnContract


@dataclass(slots=True)
class ObjectProxy:
    _hook_object: type | None
    source_skill_name: str
    source_method_name: str
    create_time: float
    renewal_time: float
    ttl: float
    object_id: str
    default_goal_id: str | None = None

    @property
    def object(self) -> type | None:
        """没啥用，就是防御一下乱改代理的类"""
        if self.expired():
            return None

        return self._hook_object

    @property
    def class_name(self) -> str | None:
        obj = self.object
        if obj is None:
            return None

        return type(obj).__name__

    def expire_at_timestamp(self) -> float:
        return self.renewal_time + self.ttl

    def expire_at(self) -> str:
        """返回自动回收的提示字符串，主要是 LLM 阅读友好"""
        expire = self.renewal_time + self.ttl
        return timestamp2text(expire)

        # 花里胡哨
        # remaining = expire - now
        # if remaining <= 0:
        #     return "已过期"
        #
        # elif remaining <= 60:
        #     return "一分钟内"
        #
        # elif remaining <= 3600:
        #     if remaining == 3600:
        #         return "1 小时"
        #
        #     minutes = ceil(remaining / 60)
        #     return f"{minutes} 分钟"
        #
        # elif remaining <= 3600 * 6:
        #     if remaining == 3600 * 6:
        #         return "6 小时"
        #
        #     total_minutes = ceil(remaining / 60)
        #     hours, minutes = divmod(total_minutes, 60)
        #     if minutes == 0:
        #         return f"{hours} 小时"
        #
        #     return f"{hours} 小时 {minutes} 分钟"
        #
        # else:
        #     return datetime.fromtimestamp(expire).isoformat()

    def expired(self, now: float | None = None) -> bool:
        """判断是否过期"""
        if now is None:
            now = time.time()

        return now >= self.renewal_time + self.ttl

    def renew(self, now: float | None = None) -> None:
        """从当前时刻重新开始计算动态 TTL。"""
        self.renewal_time = time.time() if now is None else now

    def kill(self):
        self._hook_object = None


class _ObjectAttributeGetResult(TypedDict):
    success: bool
    object_id: str
    attribute: str
    value: Any


class _ObjectAttributeSetResult(TypedDict):
    success: bool
    object_id: str
    attribute: str
    new_value: Any


class _ObjectRenewResult(TypedDict):
    success: bool
    object_id: str
    ttl: float
    expires_at: str


class _ObjectActiveListResult(TypedDict):
    objects: dict
    message: str


class _ObjectInfoResult(TypedDict):
    object_id: str
    object_class_name: str
    source_skill_name: str
    source_tool_name: str
    expired_at: str
    attributes: list[str]
    methods: list[str]


class _ObjectToolSchemaResult(TypedDict):
    object_id: str
    object_class_name: str
    object_class_key: str
    source_skill_name: str
    source_tool_name: str
    schema: dict
    message: str


class _ObjectExecuteResult(TypedDict):
    object_id: str
    object_class_name: str
    object_class_key: str
    source_skill_name: str
    source_tool_name: str
    exceptions: list[str]
    result: Any
    message: str


class _ObjectKillResult(TypedDict):
    object_id: list[str]
    message: str


class AgentObjectToolManager:
    """类对象方法管理器"""
    COUNTER = count()
    def __init__(self):
        # 数据结构
        self.object_tools: dict[str, dict[str, AgentObjectTool]] = {}  # {skill_name: {method_name: 对象工具封装}}，这个管注册
        self._hook_objects: dict[str, ObjectProxy] = {}  # {object_id: 托管对象},这个管运行
        self._object_identity_mapping: dict[int, str] = {}  # {id(object): object_id}
        self._method_catalogs: dict[str, dict[type, ObjectToolsMethods]] = {}
        self._ttl_heap = []
        self._close_tasks: set[asyncio.Task[None]] = set()
        TIMER.register_sync(self._drain_expired_object, TimeInterval.FIVE_MINUTE)

    # =========================================================
    # 框架逻辑
    # =========================================================

    def set_method_catalog(self, skill_name: str, classes: dict[type, ObjectToolsMethods]) -> None:
        """保存 Skill 已过滤的对象方法目录。"""
        self._method_catalogs[skill_name] = classes

    def register(
            self,
            skill_name: str,
            method_name: str,
            func: Callable[..., Any | Awaitable[Any]],
            declared_object_classes: set[type],
            skill_classes: set[type]
    ) -> Callable:
        """
        注册对象函数、包装函数对象
        :param skill_name: 来源 SKILL 的名字
        :param method_name: 显式传入函数名
        :param func: 函数本体，对象
        :param declared_object_classes:
        :param skill_classes:
        :return:
        """
        if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
            raise ObjectToolRegistrationError("对象工具不支持生成器或异步生成器函数")

        registered = self.object_tools.get(skill_name, {}).get(method_name)
        if registered is not None:
            if registered.origin_method is func:
                return registered.wrapped_method

            raise ObjectToolRegistrationError(
                f"对象工具注册冲突: {skill_name}:{method_name}"
            )

        contract = self._build_return_contract(
            func,
            declared_object_classes,
            skill_classes,
        )

        if inspect.iscoroutinefunction(func):
            async def _async_tool_wrapper(*args, **kwargs) -> Any:
                """异步函数包装器"""
                result = await func(*args, **kwargs)
                return self._convert_result(
                    result,
                    skill_name,
                    method_name,
                    contract,
                )

            wrapped = wraps(func)(_async_tool_wrapper)

        else:
            def _sync_tool_wrapper(*args, **kwargs) -> Any:
                """同步函数包装器"""
                result = func(*args, **kwargs)
                return self._convert_result(
                    result,
                    skill_name,
                    method_name,
                    contract,
                )

            wrapped = wraps(func)(_sync_tool_wrapper)

        # noinspection PyUnresolvedReferences
        wrapped.__annotations__ = {
            **func.__annotations__,
            "return": contract.exposed_annotation,
        }
        wrapped.__signature__ = inspect.signature(func).replace(
            return_annotation=contract.exposed_annotation,
        )

        package = AgentObjectTool(
            skill_name=skill_name,
            method_name=method_name,
            origin_method=func,
            wrapped_method=wrapped,
            return_contract=contract,
        )
        self.object_tools.setdefault(skill_name, {})[method_name] = package
        return wrapped

    @staticmethod
    def _build_return_contract(
            func: Callable,
            declared_object_classes: set[type],
            skill_classes: set[type]
    ) -> ObjectReturnContract:
        """构造返回值注解契约，以及允许托管的具体运行时类。"""
        declared = frozenset(declared_object_classes)
        if not declared or not all(inspect.isclass(item) for item in declared):
            raise ObjectToolRegistrationError("对象工具必须声明至少一个合法对象类")

        allowed_runtime_classes = frozenset(
            candidate
            for candidate in skill_classes
            if any(
                AgentObjectToolManager._is_same_or_subclass(candidate, parent)
                for parent in declared
            )
        )
        if not allowed_runtime_classes:
            raise ObjectToolRegistrationError("对象工具没有可托管的运行时类")

        origin_annotation = get_type_hints(func, include_extras=True).get(
            "return",
            inspect.Signature.empty,
        )
        exposed_annotation = AgentObjectToolManager._replace_object_annotation(
            origin_annotation,
            declared,
        )
        return ObjectReturnContract(
            origin_annotation=origin_annotation,
            exposed_annotation=exposed_annotation,
            declared_object_classes=declared,
            allowed_runtime_classes=allowed_runtime_classes,
        )

    @staticmethod
    def _is_same_or_subclass(candidate: type, parent: type) -> bool:
        if candidate is parent:
            return True

        try:
            return issubclass(candidate, parent)

        except TypeError:
            return False

    @staticmethod
    def _replace_object_annotation(
            annotation: Any,
            object_classes: frozenset[type]
    ) -> Any:
        if any(annotation is item for item in object_classes):
            return str

        origin = get_origin(annotation)
        if origin in (UnionType, Union):
            converted = tuple(
                AgentObjectToolManager._replace_object_annotation(item, object_classes)
                for item in get_args(annotation)
            )
            return reduce(or_, converted)

        if origin is Annotated:
            base, *metadata = get_args(annotation)
            converted_base = AgentObjectToolManager._replace_object_annotation(
                base,
                object_classes,
            )
            return Annotated[converted_base, *metadata]

        return annotation

    def _convert_result(
            self,
            result: Any,
            skill_name: str,
            source_name: str,
            contract: ObjectReturnContract
    ) -> Any | str:
        """将合法对象转换成 ID；可序列化的注解偏差仅记录警告。"""
        if type(result) in contract.allowed_runtime_classes:
            return self._store_object(result, skill_name, source_name)

        annotation_matches = self._matches_annotation(
            result,
            contract.origin_annotation,
        )
        if not annotation_matches:
            _log.warning(
                f"对象工具 [{skill_name}:{source_name}] 返回值与注解不一致: "
                f"declared={contract.origin_annotation!r}, actual={type(result)!r}"
            )

        try:
            json.dumps(result, ensure_ascii=False, allow_nan=False)

        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise ObjectToolReturnTypeError(
                f"对象工具 [{skill_name}:{source_name}] 返回了无法托管且无法 JSON 序列化的 "
                f"{type(result).__name__}"
            ) from exc

        return result

    def _store_object(
            self,
            result: Any,
            skill_name: str,
            source_name: str
    ) -> str:
        """托管新对象；同一个仍有效的实例复用原 ID 并续期。"""
        now = time.time()
        identity = id(result)
        known_id = self._object_identity_mapping.get(identity)

        # 存在就续期
        if known_id is not None:
            known_proxy = self._hook_objects.get(known_id)
            if (
                    known_proxy is not None
                    and known_proxy.object is result
                    and not known_proxy.expired(now)
            ):
                known_proxy.renew(now)
                return known_id

        object_id = f"obj:{skill_name}:{source_name}:{next_time_id()}"
        while object_id in self._hook_objects:
            object_id = f"obj:{skill_name}:{source_name}:{next_time_id()}"

        self._hook_objects[object_id] = proxy = ObjectProxy(
            _hook_object=result,
            source_skill_name=skill_name,
            source_method_name=source_name,
            create_time=now,
            renewal_time=now,
            ttl=SETTING_CFG.Agent.DefaultHookObjectTTL,
            object_id=object_id,
            default_goal_id=task_goal_id.get(),
        )
        self._object_identity_mapping[identity] = object_id
        heapq.heappush(self._ttl_heap, (proxy.expire_at_timestamp(), next(self.COUNTER), object_id))
        return object_id

    @staticmethod
    def _matches_annotation(value: Any, annotation: Any) -> bool:
        """宽容校验只用于诊断，不作为可序列化普通结果的拒绝条件。"""
        if annotation in (Any, inspect.Signature.empty):
            return True

        if is_typeddict(annotation):
            return isinstance(value, dict)

        origin = get_origin(annotation)
        if origin is Annotated:
            return AgentObjectToolManager._matches_annotation(
                value,
                get_args(annotation)[0],
            )

        if origin in (UnionType, Union):
            return any(
                AgentObjectToolManager._matches_annotation(value, item)
                for item in get_args(annotation)
            )

        if origin is Literal:
            return value in get_args(annotation)

        if annotation is type(None):
            return value is None

        if origin in (list, set, frozenset):
            if type(value) is not origin:
                return False

            arguments = get_args(annotation)
            return not arguments or all(
                AgentObjectToolManager._matches_annotation(item, arguments[0])
                for item in value
            )

        if origin is tuple:
            if type(value) is not tuple:
                return False

            arguments = get_args(annotation)
            if not arguments:
                return True

            if len(arguments) == 2 and arguments[1] is Ellipsis:
                return all(
                    AgentObjectToolManager._matches_annotation(item, arguments[0])
                    for item in value
                )

            return len(value) == len(arguments) and all(
                AgentObjectToolManager._matches_annotation(item, expected)
                for item, expected in zip(value, arguments)
            )

        if origin is dict:
            if type(value) is not dict:
                return False

            arguments = get_args(annotation)
            if len(arguments) != 2:
                return True

            key_type, value_type = arguments
            return all(
                AgentObjectToolManager._matches_annotation(key, key_type)
                and AgentObjectToolManager._matches_annotation(item, value_type)
                for key, item in value.items()
            )

        if inspect.isclass(annotation):
            if annotation in {str, int, float, bool, bytes}:
                return type(value) is annotation

            return isinstance(value, annotation)

        return True

    def _get_object_proxy(self, object_id: str) -> ObjectProxy:
        """获取对象代理，没有直接报错"""
        proxy = self._hook_objects.get(object_id)
        if proxy is None:
            raise ObjectToolProxyNotFoundError(object_id)

        return proxy

    @staticmethod
    def _check_json_serialization(obj: Any) -> bool:
        try:
            json.dumps(obj, ensure_ascii=False, allow_nan=False)

        except (TypeError, ValueError, OverflowError, RecursionError):
            return False

        return True

    @staticmethod
    def _get_attribute_names(obj: object) -> list[str]:
        """静态获取公开属性名，避免执行属性的 getter。"""
        attributes = []
        for name, raw in inspect.getmembers_static(obj):
            if name.startswith('_'):
                continue

            if isinstance(raw, (staticmethod, classmethod)) or inspect.isroutine(raw):
                continue

            attributes.append(name)

        return attributes

    def _drain_expired_object(self):
        """回收已经过期的对象"""
        # 直接用堆，O(1)检查
        now = time.time()
        while self._ttl_heap and self._ttl_heap[0][0] < now:
            _, _, object_id = heapq.heappop(self._ttl_heap)
            proxy = self._hook_objects.get(object_id)
            if proxy is None:
                continue

            # 判断是否真的过期，不然就重新推进去，重复也没关系
            if not proxy.expired(now):
                heapq.heappush(self._ttl_heap, (proxy.expire_at_timestamp(), next(self.COUNTER), object_id))
                continue

            self._kill_proxy(object_id)

    def _kill_proxy(self, object_id: str) -> asyncio.Task[None] | None:
        """移除对象 ID，有 close 方法时在 Agent 事件循环中安排关闭。"""
        proxy = self._hook_objects.pop(object_id, None)
        if proxy is None:
            return None

        instance = proxy._hook_object
        self._object_identity_mapping.pop(id(instance), None)
        proxy.kill()
        try:
            close = getattr(instance, "close", None)
        except Exception as exc:
            _log.error(f"托管对象 [{object_id}] 获取 close 方法失败", exc=exc)
            return None

        if not callable(close):
            return None

        task = asyncio.create_task(self._close_object(object_id, close))
        self._close_tasks.add(task)
        task.add_done_callback(self._close_tasks.discard)
        return task

    @staticmethod
    async def _close_object(object_id: str, close: Callable[[], Any]) -> None:
        try:
            if inspect.iscoroutinefunction(close):
                await close()
            else:
                # noinspection PyTypeChecker
                result = await asyncio.get_running_loop().run_in_executor(AGENT_EXECUTOR, close)
                if inspect.isawaitable(result):
                    await result

        except Exception as exc:
            _log.error(f"托管对象 [{object_id}] 关闭失败", exc=exc)

    # =========================================================
    # 模块接口，不直接给 LLM
    # =========================================================

    def create_proxy(
            self,
            obj: type,
            skill_name: str,
            method_name: str
    ) -> str:
        """托管一个对象，返回 object_id，提供给外部使用"""
        return self._store_object(result=obj, skill_name=skill_name, source_name=method_name)

    def active_object_list(self) -> dict:
        if not self._hook_objects:
            return {}

        result = {}
        now = time.time()
        for object_id, proxy in self._hook_objects.items():
            if proxy.expired(now):
                continue

            result.setdefault(proxy.source_skill_name, {}).setdefault(proxy.source_method_name, []).append(object_id)

        return result

    # =========================================================
    # 对象方法通用接口，直接对接 LLM
    # =========================================================

    def get_attr(self, object_id: str, attribute: str) -> _ObjectAttributeGetResult:
        """
        读取指定对象属性.
        :param object_id: 对象id.
        :param attribute: 属性名，不支持私有属性.
        :return: 成功: 操作结果字典; 失败: 抛出异常.
        """
        if attribute.startswith('_'):
            raise ObjectToolAttributeError("对象工具不允许访问私有属性")

        proxy = self._get_object_proxy(object_id)
        obj = proxy.object
        if obj is None:
            raise ObjectToolProxyNotFoundError(object_id)

        try:
            value = getattr(obj, attribute)

        except AttributeError as exc:
            raise ObjectToolAttributeError(
                f"对象 [{object_id}] 属性 [{attribute}] 不存在或不可读"
            ) from exc

        if not self._check_json_serialization(value):
            raise ObjectToolAttributeError(f"对象 [{object_id}] 属性 [{attribute}] 无法序列化")

        proxy.renew()
        return _ObjectAttributeGetResult(
            success=True,
            object_id=object_id,
            attribute=attribute,
            value=value
        )

    def set_attr(self, object_id: str, attribute: str, value: Any) -> _ObjectAttributeSetResult:
        """
        修改指定对象的属性，不允许新增属性.
        :param object_id: 对象id.
        :param attribute: 属性名，不支持私有属性/不存在的属性.
        :param value: 新值.
        :return: 成功: 操作结果字典; 失败: 抛出异常
        """
        if attribute.startswith('_'):
            raise ObjectToolAttributeError("对象工具不允许修改私有属性")

        proxy = self._get_object_proxy(object_id)
        obj = proxy.object
        if obj is None:
            raise ObjectToolProxyNotFoundError(object_id)

        # 静态读取只检查属性是否存在，避免为赋值额外执行 property getter。
        try:
            raw = inspect.getattr_static(obj, attribute)

        except AttributeError as exc:
            raise ObjectToolAttributeError(
                f"对象 [{object_id}] 不存在名为 [{attribute}] 的属性"
            ) from exc

        if inspect.isroutine(raw) or isinstance(raw, (staticmethod, classmethod)):
            raise ObjectToolAttributeError(f"对象 [{object_id}] 不允许覆盖方法 [{attribute}]")

        setattr(obj, attribute, value)
        proxy.renew()
        return _ObjectAttributeSetResult(
            success=True,
            object_id=object_id,
            attribute=attribute,
            new_value=value
        )

    def renew_object(self, object_id: str, new_ttl: float) -> _ObjectRenewResult:
        """
        给指定对象设置新的自动回收 TTL，以当前时间为起点计算.
        :param object_id: 对象id.
        :param new_ttl: 新的 TTL，单位为秒.
        :return: 成功: 操作结果字典; 失败: 抛出异常
        """
        if isinstance(new_ttl, bool) or not isinstance(new_ttl, (int, float)):
            raise TypeError("new_ttl 必须是数值")

        if not isfinite(new_ttl) or new_ttl <= 0:
            raise ValueError("new_ttl 必须是大于 0 的有限数值")

        proxy = self._get_object_proxy(object_id)
        if proxy.object is None:
            raise ObjectToolProxyNotFoundError(object_id)

        proxy.ttl = new_ttl
        proxy.renew()

        # 直接推入一个新的
        heapq.heappush(self._ttl_heap, (proxy.expire_at_timestamp(), next(self.COUNTER), proxy.object_id))
        return _ObjectRenewResult(
            success=True,
            object_id=object_id,
            ttl=proxy.ttl,
            expires_at=proxy.expire_at()
        )

    def get_active_object_list(self) -> _ObjectActiveListResult:
        """
        获取活跃对象列表.
        :return: 成功/失败: 返回当前活跃的对象结果字典，按照 `skill_name -> tool_name -> object_id` 划分
        """
        objects = self.active_object_list()
        if not objects:
            return _ObjectActiveListResult(
                objects=objects,
                message="无活跃对象"
            )

        return _ObjectActiveListResult(
                objects=objects,
                message="获取成功"
            )

    def get_object_info(self, object_id: str) -> _ObjectInfoResult:
        """
        获取指定对象的公开属性名和已注册的方法名，查询成功后续期。
        :param object_id: 对象id.
        :return: 成功: 对象详细信息的字典; 失败： 抛出对应异常
        """
        proxy = self._get_object_proxy(object_id)
        obj = proxy.object
        if obj is None:
            raise ObjectToolProxyNotFoundError(object_id)

        obj_class = type(obj)
        attributes = self._get_attribute_names(obj)
        directory = self._method_catalogs.get(proxy.source_skill_name, {}).get(obj_class)
        methods = []
        if directory is not None:
            methods = sorted(name for name in directory.methods if not name.startswith('_'))

        now = time.time()
        result = _ObjectInfoResult(
            object_id=object_id,
            object_class_name=obj_class.__name__,
            source_skill_name=proxy.source_skill_name,
            source_tool_name=proxy.source_method_name,
            expired_at=timestamp2text(now + proxy.ttl),
            attributes=attributes,
            methods=methods
        )
        proxy.renew(now)
        return result

    def get_object_method_schema(self, object_id: str, method_name: str) -> _ObjectToolSchemaResult:
        """
        获取指定对象的指定方法的详细调用 schema.
        :param object_id: 对象id.
        :param method_name: 对象方法名，可先调用 `get_object_info` 获取.
        :return: 返回对象 ID、来源 SKILL 和工具、类名、完整类标识 object_class_key、方法 schema 和说明。
            同一 SKILL 下具有相同类标识的对象共用该方法 schema。失败时抛出异常。
        """
        proxy = self._get_object_proxy(object_id)
        obj = proxy.object
        if obj is None:
            raise ObjectToolProxyNotFoundError(object_id)

        obj_class = type(obj)
        classes = self._method_catalogs.get(proxy.source_skill_name, {})
        directory = classes.get(obj_class)
        if method_name.startswith('_') or directory is None or method_name not in directory.methods:
            raise ObjectToolAttributeError(f"对象 [{object_id}] 没有可用方法 [{method_name}]")

        # 绑定目录中登记的描述器，避免取值时执行实例上的 property 或 __getattr__。
        raw = inspect.getattr_static(directory.hook_class, method_name, None)
        func = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw
        if func is not directory.methods[method_name]:
            raise ObjectToolAttributeError(f"对象 [{object_id}] 方法 [{method_name}] 已变更")

        method = raw.__get__(obj, obj_class)
        schema_target = method
        return_classes = directory.sub_object_methods.get(method_name, ())
        message = f"此为系统自动生成的对象工具 '{method_name}' 的 schema，适用同一个 SKILL 下同一个类的所有对象。"
        if return_classes:
            signature = inspect.signature(method)
            hints = get_type_hints(method, include_extras=True)
            exposed_return = self._replace_object_annotation(
                hints.get("return", signature.return_annotation),
                frozenset(return_classes),
            )

            @wraps(method)
            def schema_view(*args, **kwargs):
                return method(*args, **kwargs)

            schema_view.__annotations__ = {**hints, "return": exposed_return}
            schema_view.__signature__ = signature.replace(return_annotation=exposed_return)
            schema_target = schema_view
            message += "方法返回的对象会转换为可继续使用的 object_id 字符串。"

        schema = build_tool_payloads(schema_target)["openai"]["function"]
        schema["name"] = method_name
        proxy.renew()
        return _ObjectToolSchemaResult(
            object_id=object_id,
            object_class_name=obj_class.__name__,
            object_class_key=object_class_key(obj_class),
            source_skill_name=proxy.source_skill_name,
            source_tool_name=proxy.source_method_name,
            schema=schema,  # type: ignore
            message=message,
        )

    async def close(self) -> None:
        """Release all objects and wait for their close callbacks."""
        for object_id in list(self._hook_objects):
            self._kill_proxy(object_id)

        await asyncio.gather(*self._close_tasks)

    async def kill_object(self, object_id: str) -> _ObjectKillResult:
        """
        输入 object_id 显式回收对象，并尝试执行对象的 close()。
        :param object_id: 已托管对象的 ID.
        :return: 操作结果字典
        """
        closing = self._kill_proxy(object_id)
        if closing is not None:
            await asyncio.shield(closing)

        return _ObjectKillResult(
            object_id=[object_id],
            message="已回收以上对象"
        )

    async def kill_object_many(self, skill_name: str, method_name: str = "") -> _ObjectKillResult:
        """
        根据 SKILL 和工具名字批量回收对象，每次调用最多指定一个 SKILL，回收后的对象无法再调用.
        :param skill_name: 必须传入.
        :param method_name: 可选，若不传入，则回收指定 SKILL 下的所有对象; 若传入，则回收该 SKILL 下所有由指定工具生成的对象.
        :return: 操作结果字典
        """
        select = [proxy for proxy in self._hook_objects.values() if proxy.source_skill_name == skill_name]
        if method_name:
            select = [proxy for proxy in select if proxy.source_method_name == method_name]

        if not select:
            return _ObjectKillResult(
                object_id=[],
                message="未找到符合要求的对象"
            )

        object_ids = [proxy.object_id for proxy in select]
        for oid in object_ids:
            closing = self._kill_proxy(oid)
            if closing is not None:
                await asyncio.shield(closing)

        return _ObjectKillResult(
            object_id=object_ids,
            message="已回收以上对象"
        )
