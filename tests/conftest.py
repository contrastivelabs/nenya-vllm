"""Stand-ins for the few vLLM names nenya_vllm/tool_parser.py imports, used only where vLLM is not installed (a laptop),
so tests/test_tool_parser.py runs there too. On a box with vLLM the real modules are used and this file does nothing.

The stand-ins mirror vLLM 0.33's interfaces as the parser uses them. get_function_parameters returns a tool's parameters only when the tool
is strict, as vLLM does without --tool-strict-level.
"""

import importlib.util
import logging
import sys
import types
from dataclasses import dataclass


def _stand_ins():
    @dataclass
    class FunctionCall:
        name: str
        arguments: str

    @dataclass
    class ToolCall:
        function: FunctionCall
        id: str = "call_0"
        type: str = "function"

    @dataclass
    class DeltaFunctionCall:
        name: str = None
        arguments: str = None

    @dataclass
    class DeltaToolCall:
        index: int
        id: str = None
        type: str = None
        function: DeltaFunctionCall = None

    @dataclass
    class DeltaMessage:
        content: str = None
        tool_calls: list = None

    @dataclass
    class ExtractedToolCallInformation:
        tools_called: bool
        tool_calls: list
        content: str = None

    class ToolParser:
        def __init__(self, tokenizer, tools=None):
            self.model_tokenizer = tokenizer
            self.prev_tool_call_arr, self.current_tool_id, self.streamed_args_for_tool = [], -1, []

    def get_function_parameters(function):
        return getattr(function, "parameters", None) if getattr(function, "strict", False) else None

    return {
        "vllm": {}, "vllm.entrypoints": {}, "vllm.entrypoints.generate": {}, "vllm.entrypoints.generate.base": {},
        "vllm.entrypoints.generate.base.protocol": dict(
            DeltaFunctionCall=DeltaFunctionCall, DeltaMessage=DeltaMessage, DeltaToolCall=DeltaToolCall,
            ExtractedToolCallInformation=ExtractedToolCallInformation, FunctionCall=FunctionCall, ToolCall=ToolCall),
        "vllm.logger": dict(init_logger=logging.getLogger),
        "vllm.renderers": {}, "vllm.renderers.chat_utils": dict(make_tool_call_id=lambda: "call_x"),
        "vllm.tool_parsers": {},
        "vllm.tool_parsers.abstract_tool_parser": dict(ToolParser=ToolParser),
        "vllm.tool_parsers.structural_tag_registry": dict(
            get_function_parameters=get_function_parameters,
            register_vllm_structural_tag=lambda name: (lambda fn: fn)),
    }


if importlib.util.find_spec("vllm") is None:
    for _name, _attrs in _stand_ins().items():
        _mod = types.ModuleType(_name)
        _mod.__dict__.update(_attrs)
        _mod.__nenya_stand_in__ = True
        sys.modules[_name] = _mod
