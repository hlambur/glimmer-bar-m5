"""Glimmer's native message format and OpenAI-compatible function calls."""
import json
import re
import secrets
from datetime import date
from typing import Annotated, Literal

from pydantic import AliasChoices, AliasPath, BaseModel, Field, Json

from glimmer import ASSISTANT_TO, CONTEXT, MESSAGE

Effort = Literal["off", "low", "medium", "high", "xhigh"]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]+$")]


class Function(BaseModel):
    name: Name
    description: str = ""
    parameters: dict = {}


class Tool(BaseModel):
    type: Literal["function"] = "function"
    function: Function


class Invocation(BaseModel):
    name: Name
    arguments: dict | Json[dict]


class Call(BaseModel):
    id: str
    function: Invocation


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class Message(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[TextPart] | None = None
    reasoning_content: str | None = None
    tool_calls: list[Call] | None = None
    tool_call_id: str | None = None


class Chat(BaseModel):
    model: Literal["glimmer-1.5"] = "glimmer-1.5"
    messages: list[Message] = Field(min_length=1)
    tools: list[Tool] | None = None
    tool_choice: Literal["auto", "none", "required"] | Tool | None = None
    max_tokens: int = Field(default=512, ge=1, le=CONTEXT,
                            validation_alias=AliasChoices("max_tokens", "max_completion_tokens"))
    temperature: float = Field(default=0, ge=0, le=2)
    stream: bool = False
    stream_options: dict[str, bool] | None = None
    reasoning_effort: Effort = Field(default="off", validation_alias=AliasChoices(
        "reasoning_effort", AliasPath("chat_template_kwargs", "reasoning_effort")))


def prompt(chat, template):
    tools = {} if chat.tool_choice == "none" else {t.function.name: t.function for t in chat.tools or []}
    if set(tools) & {"user", "commentary", "self"}:
        raise ValueError("Tool name conflicts with a message recipient")
    force = isinstance(chat.tool_choice, Tool) or chat.tool_choice == "required"
    if isinstance(chat.tool_choice, Tool):
        name = chat.tool_choice.function.name
        if name not in tools:
            raise ValueError("Unknown tool_choice")
        tools = {name: tools[name]}
    if force and not tools:
        raise ValueError("tool_choice requires a tool")

    turns, names = [], {}
    for m in chat.messages:
        turn = m.model_dump(exclude_none=True)
        turn["content"] = m.content if isinstance(m.content, str) else "".join(p.text for p in m.content or [])
        if m.role == "assistant":
            names.update((c.id, c.function.name) for c in m.tool_calls or [])
        if m.role == "tool":
            if m.tool_call_id not in names:
                raise ValueError("Unknown tool_call_id")
            turn["name"] = names[m.tool_call_id]
        turns.append(turn)

    off = chat.reasoning_effort == "off"
    if off and not tools and not names:
        parts = ["<|begin_of_text|>"]
        for m in turns:
            role = "assistant to=user" if m["role"] == "assistant" else m["role"]
            parts.append(f"<|start|>{role}<|message|>" + m["content"].replace("<|", "< |") + "<|eot|>")
        return "".join(parts) + "<|start|>assistant to=user<|message|>", "user", tools

    if turns[0]["role"] not in ("system", "developer"):
        turns.insert(0, dict(role="system", content=""))
    if not tools and turns[0]["content"]:
        turns[0]["content"] += "\n\nNo tools or web access are available. Answer directly and state any uncertainty."
    if force:
        turns[0]["content"] += "\n\nYou must call an available function."
    text = template.render(messages=turns, tools=[f.model_dump() for f in tools.values()],
                           reasoning_effort="low" if off else chat.reasoning_effort,
                           bos_token="<|begin_of_text|>", current_date=date.today().isoformat(),
                           add_generation_prompt=True)
    if off:
        # Keep the effort instruction after the shared tool definitions.
        header, end, body = text.partition("<|eot|>")
        direct = "\n\nReasoning strength: 0. Respond directly without a self message."
        head, marker, recipients = header.rpartition("\n\nUse the appropriate recipient")
        head = head.removesuffix("\n\nReasoning strength: 8.") if marker else header
        text = head + direct + (marker + recipients if marker else "") + end + body
    recipient = "user" if off and not tools else None
    if force and len(tools) == 1:
        recipient = next(iter(tools))
    if recipient:
        text += f" to={recipient}<|message|>"
    elif off:
        # Replay the same empty thinking header on earlier direct turns, too.
        start = "<|eot|><|start|>assistant"
        empty = " to=self<|message|><|eom|><|start|>assistant"
        text = text + empty if any(m.reasoning_content for m in chat.messages) else text.replace(start, start + empty)
    return text, recipient, tools


def tool_call(body, recipient, tools):
    # ATEM contains raw string values, including newlines, '<' and '&'.
    match = re.fullmatch(r'\s*<atem:function_calls>\s*<atem:invoke name="([^"]+)">(.*?)'
                         r'</atem:invoke>\s*</atem:function_calls>\s*', body, re.S)
    if not match or match[1] not in tools or recipient not in (match[1], "tool"):
        raise ValueError("Invalid function invocation")
    name, params = match.groups()
    schema = tools[name].parameters
    args = {}
    while params.strip():
        param = re.match(r'\s*<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', params, re.S)
        if not param or param[1] in args:
            raise ValueError("Malformed or duplicate parameter")
        key, value = param.groups()
        props = schema.get("properties", {})
        if key not in props and schema.get("additionalProperties") is False:
            raise ValueError("Unknown parameter")
        kind = props.get(key, {}).get("type")
        if kind in ("integer", "number", "boolean", "array", "object", "null"):
            value = json.loads(value)
            types = {"integer": (int,), "number": (int, float), "boolean": (bool,),
                     "object": (dict,), "array": (list,), "null": (type(None),)}
            if type(value) not in types[kind]:
                raise ValueError("Wrong parameter type")
        args[key] = value
        params = params[param.end():]
    if not set(schema.get("required", ())) <= args.keys():
        raise ValueError("Missing required parameter")
    return dict(id="call_" + secrets.token_hex(12), type="function",
                function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False, allow_nan=False)))


class Reply:
    """Decode one native assistant turn, buffering only headers and tool arguments."""
    def __init__(self, tokenizer, recipient, tools, effort):
        self.tokenizer, self.recipient, self.tools = tokenizer, recipient, tools
        self.decoder = tokenizer.decode_stream()
        self.show_reasoning = effort != "off"
        self.buffer = [] if recipient else [ASSISTANT_TO[1]]  # prompt ends in 'assistant'
        self.calls, self.reasoning, self.finish = 0, 0, None

    def step(self, token):
        if token in (200001, 200007, 200008):  # end of text, message, turn
            target = self.recipient
            end = token != 200007 or target == "user"
            self.recipient = None
            if end:
                self.finish = "tool_calls" if self.calls else "stop"
            if target not in (None, "self", "user", "commentary"):
                try:
                    call = tool_call(self.tokenizer.decode(self.buffer), target, self.tools)
                except ValueError:
                    self.finish = "stop"
                    return {"content": "I couldn't produce a valid tool call."}
                self.buffer.clear()
                self.calls += 1
                if end:
                    self.finish = "tool_calls"
                return {"tool_calls": [dict(index=self.calls-1, **call)]}
        elif token == ASSISTANT_TO[0]:
            self.recipient = None
            self.buffer.clear()
        elif token == MESSAGE:
            self.recipient = self.tokenizer.decode(self.buffer).removeprefix("assistant to=")
            self.buffer.clear()
            self.decoder = self.tokenizer.decode_stream()
        elif self.recipient in ("self", "user", "commentary"):
            thinking = self.recipient == "self"
            self.reasoning += thinking
            if (not thinking or self.show_reasoning) and (text := self.decoder.step(token)):
                return {"reasoning_content" if thinking else "content": text}
        else:
            self.buffer.append(token)
