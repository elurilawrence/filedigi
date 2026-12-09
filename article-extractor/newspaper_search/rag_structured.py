"""Bounded, stage-aware Ollama JSON generation and strict client validation.

Do not parse message.thinking or accept a truncated reply. The fallback uses
JSON mode plus the same schema in the prompt; client validation is unchanged.
"""
from __future__ import annotations

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[2])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
import json
from typing import Any


class StructuredOutputError(RuntimeError):
    """A technical model failure, not a claim of missing newspaper evidence."""
    def __init__(self,stage:str,reason:str):
        self.stage=stage;self.reason=reason
        super().__init__(f"{stage}: {reason}")


def stage_of(schema:dict)->str:
    props=set(schema.get("properties",{}))
    if {"normalized_question","telugu_query","english_query"}<=props:return "query_understanding"
    if {"intent","target","group_by"}<=props:return "query_routing"
    if "relevant" in props:return "topic_classification"
    if "rendered_claims" in props:return "answer_rendering"
    if {"equivalent","natural"}<=props:return "render_verification"
    if "claims" in props and "status" in props:return "answer_generation"
    if {"supported","language_ok","clear_register"}<=props:return "claim_verification"
    return "preflight"


def validate_schema(value:Any,schema:dict,path="$")->None:
    typ=schema.get("type")
    ok=(typ is None or
        typ=="object" and isinstance(value,dict) or typ=="array" and isinstance(value,list) or
        typ=="string" and isinstance(value,str) or typ=="boolean" and type(value) is bool or
        typ=="integer" and type(value) is int or typ=="number" and type(value) in (int,float) or
        typ=="null" and value is None)
    if not ok:raise ValueError(f"{path}: model JSON type differs")
    if "enum" in schema and not any(type(value) is type(x) and value==x for x in schema["enum"]):
        raise ValueError(f"{path}: value not allowed")
    if isinstance(value,dict):
        props=schema.get("properties",{})
        if not set(schema.get("required",[]))<=set(value):raise ValueError(f"{path}: required model fields absent")
        if schema.get("additionalProperties") is False and not set(value)<=set(props):
            raise ValueError(f"{path}: unexpected model fields")
        for k,v in value.items():
            if k in props:validate_schema(v,props[k],f"{path}.{k}")
    elif isinstance(value,list):
        if not schema.get("minItems",0)<=len(value)<=schema.get("maxItems",1_000_000):
            raise ValueError(f"{path}: model array length differs (received {len(value)}, expected {schema.get('minItems',0)}..{schema.get('maxItems',1_000_000)})")
        if schema.get("uniqueItems") and len({json.dumps(x,sort_keys=True,ensure_ascii=False) for x in value})!=len(value):
            raise ValueError(f"{path}: duplicate items")
        for i,v in enumerate(value):
            if "items" in schema:validate_schema(v,schema["items"],f"{path}[{i}]")
    elif isinstance(value,str):
        if not schema.get("minLength",0)<=len(value)<=schema.get("maxLength",1_000_000):
            raise ValueError(f"{path}: model string length differs")


def wire_schema(x:Any)->Any:
    if isinstance(x,dict):
        # Older grammar engines may not implement every constraint. Keep
        # structural constraints on wire; every original bound stays enforced
        # by validate_schema, including when the fallback uses generic JSON.
        return {k:wire_schema(v) for k,v in x.items()
                if k not in {"minLength","maxLength","uniqueItems"}}
    if isinstance(x,list):return [wire_schema(v) for v in x]
    return x


@_telemetry_instrument("rag.structured")
def structured_call(ollama:Any,model:str,system:str,data:dict,schema:dict)->dict:
    stage=stage_of(schema)
    budgets={"query_understanding":(1200,2400),"query_routing":(1200,2400),"topic_classification":(768,1536),"answer_generation":(2048,4096),
             "claim_verification":(768,1536),"answer_rendering":(1800,3000),"render_verification":(768,1536),"preflight":(128,512)}[stage]
    schema_text=json.dumps(schema,ensure_ascii=False,separators=(",",":"))
    prompt=(system+"\nReturn exactly one complete JSON object, no explanations or markdown. "
            "Do not output hidden reasoning. Follow this exact JSON schema: "+schema_text)
    user=json.dumps(data,ensure_ascii=False,separators=(",",":"))
    reason="model did not return complete JSON"
    for i,budget in enumerate(budgets,1):
        mode="schema" if i==1 else "json"
        num_ctx=16384 if stage in {"preflight","query_understanding","query_routing","topic_classification"} else 24576
        if i==2 and stage in {"answer_generation","claim_verification"}:num_ctx=32768
        event={"stage":stage,"attempt":i,"format":mode,"num_ctx":num_ctx,"num_predict":budget,
               "input_chars":len(prompt)+len(user)}
        try:
            out=ollama.request("/api/chat",{"model":model,"stream":False,"think":False,
                "format":wire_schema(schema) if i==1 else "json",
                "messages":[{"role":"system","content":prompt},{"role":"user","content":user}],
                "options":{"temperature":0,"num_ctx":num_ctx,"num_predict":budget},"keep_alive":"5m"})
            if not isinstance(out,dict):raise ValueError("invalid model response envelope")
            msg=out.get("message")
            content=msg.get("content") if isinstance(msg,dict) else None
            thinking=msg.get("thinking") if isinstance(msg,dict) else None
            event.update(done=out.get("done"),done_reason=out.get("done_reason"),
                         prompt_eval_count=out.get("prompt_eval_count"),eval_count=out.get("eval_count"),
                         content_chars=len(content) if isinstance(content,str) else 0,
                         thinking_chars=len(thinking) if isinstance(thinking,str) else 0)
            if out.get("done") is not True:raise ValueError("incomplete response envelope")
            if out.get("done_reason") not in (None,"stop"):
                raise ValueError("model stopped early: "+str(out.get("done_reason")))
            if not isinstance(content,str) or not content.strip():raise ValueError("empty final content (thinking is not an answer)")
            value=json.loads(content)
            validate_schema(value,schema)
            if not isinstance(value,dict):raise ValueError("model JSON is not an object")
            event["status"]="response";ollama.events.append(event)
            _telemetry_event("rag.structured_attempt", "result", phase=stage, attempt=i, result="response")
            return value
        except (ValueError,TypeError,KeyError,RuntimeError) as exc:
            reason=str(exc)[:180]
            event.update(status="failed",reason=reason);ollama.events.append(event)
            _telemetry_exception("rag.structured_attempt", exc, phase=stage, attempt=i)
            # Two bounded attempts; no unbounded retries, no raw payload logging.
    raise StructuredOutputError(stage,reason)


PROBE_SCHEMA={"type":"object","additionalProperties":False,
              "properties":{"probe":{"type":"string","enum":["newspaper-rag-v1.2"]},"ok":{"type":"boolean","enum":[True]}},
              "required":["probe","ok"]}
