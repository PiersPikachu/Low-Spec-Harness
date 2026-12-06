//! Architecture files: a model described as known blocks, so a new model type needs a JSON file instead of code.
//!
//! ```json
//! { "name": "llama", "model_types": ["llama", "mistral"],
//!   "vars": { "H": "hidden_size", "NKV": "num_key_value_heads ?? num_attention_heads" },
//!   "tensors": { "embed": "model.embed_tokens.weight", "head": "lm_head.weight", "layer": "model.layers.{l}.",
//!                "tie": "tie_word_embeddings ?? false" },
//!   "embed_scale": "1",
//!   "layer": [ { "op": "norm", "x": "h", "out": "x", "w": "input_layernorm.weight", "eps": "EPS" }, ... ],
//!   "final": [ { "op": "norm", "x": "h", "w": "/model.norm.weight", "eps": "EPS" } ],
//!   "head_softcap": "0" }
//! ```
//!
//! Every value that is a number or a switch is an expression over the model's config.json (its `text_config` when it
//! has one), the `vars` (evaluated in order, each may use the ones before) and `l`, the layer index. Expressions:
//! numbers, 'strings', true/false/null, names (`rope_parameters.rope_theta`, `layer_types[l]`), `+ - * / % ^`,
//! `== != < <= > >=`, `&& || !`, `c ? a : b`, `a ?? b` (a unless it is missing / null), and the functions
//! `sqrt min max abs int bf16 len has(list, x)`. A tensor name in an op is relative to the layer prefix; one starting with `/` is a
//! full name; one ending with `?` is optional (the op runs without it, e.g. a bias).
//!
//! Ops (each reads and writes named buffers of the current tokens; `h` is the residual stream, `[n x hidden]`):
//! - `norm` x, out, w, b?, eps, kind (rms | layer), plus1 (weight is 1 + w), over groups of len(w) (per-head norms)
//! - `linear` x, out, w, b?            - `split` x, out: [names], sizes: [exprs]
//! - `rope` x, head_dim, rot, theta, style (half | interleaved), scaling (none | linear | llama3 | yarn-free table)
//! - `attention` q, k, v, out, heads, kv_heads, head_dim, scale, softcap, window (0 = none)
//! - `act` x, out, fn (silu | gelu | gelu_tanh | relu | sigmoid | identity)
//! - `mul` / `add` a, b, out           - `scale` x, by, out          - `copy` x, out
//! Any op may have `when` (skipped on layers where it is false).

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{Map, Value};

/// A parsed architecture file.
#[derive(Clone, Debug)]
pub struct Arch {
    pub name: String,
    pub model_types: Vec<String>,
    pub json: Value,
}

impl Arch {
    pub fn parse(text: &str) -> Result<Arch> {
        let json: Value = serde_json::from_str(text).context("architecture file: not JSON")?;
        let name = json.get("name").and_then(|x| x.as_str()).context("architecture file: no name")?.to_string();
        let model_types = json.get("model_types").and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect());
        for k in ["vars", "tensors", "layer"] {
            ensure!(json.get(k).is_some(), "architecture file {name}: no `{k}`");
        }
        Ok(Arch { name, model_types, json })
    }

    pub fn ops(&self, section: &str) -> Vec<Map<String, Value>> {
        self.json.get(section).and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_object().cloned()).collect())
    }

    pub fn tensor(&self, k: &str) -> Option<String> {
        self.json["tensors"].get(k).and_then(|x| x.as_str()).map(String::from)
    }

    /// The environment for a model: its text config, then the vars in order.
    pub fn env(&self, config: &Value) -> Result<Env> {
        let tc = config.get("text_config").filter(|x| x.is_object()).unwrap_or(config);
        let mut vals: Map<String, Value> = tc.as_object().cloned().unwrap_or_default();
        // top-level keys the text config lacks (tie_word_embeddings sits at the top in multimodal configs)
        if let Some(top) = config.as_object() {
            for (k, v) in top {
                vals.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        let mut env = Env { vals };
        if let Some(vars) = self.json.get("vars").and_then(|x| x.as_object()) {
            for (k, e) in vars {
                let src = e.as_str().with_context(|| format!("var {k}: not an expression string"))?;
                let v = env.eval(src).with_context(|| format!("architecture {}: var {k} = {src}", self.name))?;
                env.vals.insert(k.clone(), v);
            }
        }
        Ok(env)
    }
}

impl Arch {
    /// Per attention op of the layers, in order: (kv_heads x head_dim, window or 0), as the engine compiles them.
    pub fn attention_layout(&self, config: &Value, layers: usize) -> Result<Vec<(usize, usize)>> {
        let env = self.env(config)?;
        let mut out = vec![];
        for l in 0..layers {
            let e = env.with_layer(l);
            for op in self.ops("layer") {
                if op.get("op").and_then(|x| x.as_str()) != Some("attention") {
                    continue;
                }
                if op.contains_key("when") && !truthy(&e.field(&op, "when", None)?) {
                    continue;
                }
                out.push((e.usize(&op, "kv_heads", None)? * e.usize(&op, "head_dim", None)?, e.usize(&op, "window", Some(0))?));
            }
        }
        Ok(out)
    }
}

/// Names an expression can use.
#[derive(Clone, Debug)]
pub struct Env {
    pub vals: Map<String, Value>,
}

impl Env {
    pub fn with_layer(&self, l: usize) -> Env {
        let mut e = self.clone();
        e.vals.insert("l".into(), Value::from(l));
        e
    }

    pub fn eval(&self, src: &str) -> Result<Value> {
        let toks = lex(src)?;
        let mut p = Parser { t: &toks, i: 0, env: self };
        let v = p.ternary()?;
        ensure!(p.i == toks.len(), "unexpected `{}` in `{src}`", toks.get(p.i).map_or(String::new(), |t| format!("{t:?}")));
        Ok(v)
    }

    /// An op field: an expression string, or a JSON number / bool as is. Missing -> `default`.
    pub fn field(&self, op: &Map<String, Value>, k: &str, default: Option<Value>) -> Result<Value> {
        match op.get(k) {
            None => default.with_context(|| format!("op {}: no `{k}`", op.get("op").and_then(|x| x.as_str()).unwrap_or("?"))),
            Some(Value::String(s)) => self.eval(s).with_context(|| format!("op {} field {k} = {s}", op.get("op").and_then(|x| x.as_str()).unwrap_or("?"))),
            Some(v) => Ok(v.clone()),
        }
    }

    /// A field naming a choice (`kind`, `style`, `fn`, `score`, `scaling`): an expression giving a string, or the
    /// bare word itself when it names nothing in the config (`"style": "half"` = `"style": "'half'"`).
    pub fn word(&self, op: &Map<String, Value>, k: &str, default: &str) -> Result<String> {
        let v = self.field(op, k, Some(Value::from(default)))?;
        match v {
            Value::String(s) => Ok(s),
            Value::Null => match op.get(k).and_then(|x| x.as_str()) {
                Some(raw) if !raw.is_empty() && raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') => Ok(raw.to_string()),
                // an expression that names a missing config value: the default
                _ => Ok(default.to_string()),
            },
            v => bail!("field {k}: {v} is not a name"),
        }
    }

    pub fn num(&self, op: &Map<String, Value>, k: &str, default: Option<f64>) -> Result<f64> {
        let v = self.field(op, k, default.map(Value::from))?;
        num_of(&v).with_context(|| format!("op field {k}: {v} is not a number"))
    }

    pub fn usize(&self, op: &Map<String, Value>, k: &str, default: Option<usize>) -> Result<usize> {
        let x = self.num(op, k, default.map(|d| d as f64))?;
        ensure!(x >= 0.0 && x.fract() == 0.0, "op field {k}: {x} is not a whole number");
        Ok(x as usize)
    }

    pub fn bool(&self, op: &Map<String, Value>, k: &str, default: bool) -> Result<bool> {
        Ok(truthy(&self.field(op, k, Some(Value::Bool(default)))?))
    }

    pub fn num_of(&self, src: &str) -> Result<f64> {
        let v = self.eval(src)?;
        num_of(&v).with_context(|| format!("`{src}` = {v} is not a number"))
    }
}

pub fn num_of(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Id(String),
    Op(&'static str),
}

fn lex(s: &str) -> Result<Vec<Tok>> {
    const OPS: [&str; 24] = ["??", "==", "!=", "<=", ">=", "&&", "||", "+", "-", "*", "/", "%", "^", "<", ">", "!", "?", ":", "(", ")", "[", "]", ",", "."];
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = vec![];
    'outer: while i < b.len() {
        let c = b[i] as char;
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit()) {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'.' || ((b[i] == b'-' || b[i] == b'+') && (b[i - 1] == b'e' || b[i - 1] == b'E'))) {
                i += 1;
            }
            out.push(Tok::Num(s[st..i].parse().map_err(|_| anyhow!("bad number `{}`", &s[st..i]))?));
            continue;
        }
        if c == '\'' || c == '"' {
            let q = b[i];
            let st = i + 1;
            i += 1;
            while i < b.len() && b[i] != q {
                i += 1;
            }
            ensure!(i < b.len(), "unterminated string in `{s}`");
            out.push(Tok::Str(s[st..i].to_string()));
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
                i += 1;
            }
            out.push(Tok::Id(s[st..i].to_string()));
            continue;
        }
        for op in OPS {
            if s[i..].starts_with(op) {
                out.push(Tok::Op(op));
                i += op.len();
                continue 'outer;
            }
        }
        bail!("unexpected `{c}` in `{s}`");
    }
    Ok(out)
}

struct Parser<'a> {
    t: &'a [Tok],
    i: usize,
    env: &'a Env,
}

fn n(v: &Value, what: &str) -> Result<f64> {
    num_of(v).ok_or_else(|| if v.is_null() { anyhow!("{what}: a config value is missing") } else { anyhow!("{what}: {v} is not a number") })
}

fn num(x: f64) -> Value {
    if x.fract() == 0.0 && x.abs() < 9e15 {
        Value::from(x as i64)
    } else {
        serde_json::Number::from_f64(x).map_or(Value::Null, Value::Number)
    }
}

impl Parser<'_> {
    fn peek(&self, op: &str) -> bool {
        matches!(self.t.get(self.i), Some(Tok::Op(o)) if *o == op)
    }
    fn eat(&mut self, op: &str) -> bool {
        let y = self.peek(op);
        if y {
            self.i += 1;
        }
        y
    }
    fn expect(&mut self, op: &str) -> Result<()> {
        ensure!(self.eat(op), "expected `{op}`");
        Ok(())
    }

    fn ternary(&mut self) -> Result<Value> {
        let c = self.or()?;
        if self.eat("?") {
            let a = self.ternary()?;
            self.expect(":")?;
            let b = self.ternary()?;
            return Ok(if truthy(&c) { a } else { b });
        }
        Ok(c)
    }
    fn or(&mut self) -> Result<Value> {
        let mut a = self.and()?;
        while self.eat("||") {
            let b = self.and()?;
            a = Value::Bool(truthy(&a) || truthy(&b));
        }
        Ok(a)
    }
    fn and(&mut self) -> Result<Value> {
        let mut a = self.cmp()?;
        while self.eat("&&") {
            let b = self.cmp()?;
            a = Value::Bool(truthy(&a) && truthy(&b));
        }
        Ok(a)
    }
    fn cmp(&mut self) -> Result<Value> {
        let a = self.fallback()?;
        for op in ["==", "!=", "<=", ">=", "<", ">"] {
            if self.eat(op) {
                let b = self.fallback()?;
                let r = match op {
                    "==" => eq(&a, &b),
                    "!=" => !eq(&a, &b),
                    _ => {
                        let (x, y) = (n(&a, op)?, n(&b, op)?);
                        match op {
                            "<=" => x <= y,
                            ">=" => x >= y,
                            "<" => x < y,
                            _ => x > y,
                        }
                    }
                };
                return Ok(Value::Bool(r));
            }
        }
        Ok(a)
    }
    fn fallback(&mut self) -> Result<Value> {
        let mut a = self.add()?;
        while self.eat("??") {
            let b = self.add()?;
            if a.is_null() {
                a = b;
            }
        }
        Ok(a)
    }
    fn add(&mut self) -> Result<Value> {
        let mut a = self.mul()?;
        loop {
            if self.eat("+") {
                let b = self.mul()?;
                a = match (&a, &b) {
                    (Value::String(x), Value::String(y)) => Value::String(format!("{x}{y}")),
                    _ => num(n(&a, "+")? + n(&b, "+")?),
                };
            } else if self.eat("-") {
                let b = self.mul()?;
                a = num(n(&a, "-")? - n(&b, "-")?);
            } else {
                return Ok(a);
            }
        }
    }
    fn mul(&mut self) -> Result<Value> {
        let mut a = self.pow()?;
        loop {
            let op = if self.eat("*") {
                "*"
            } else if self.eat("/") {
                "/"
            } else if self.eat("%") {
                "%"
            } else {
                return Ok(a);
            };
            let b = self.pow()?;
            let (x, y) = (n(&a, op)?, n(&b, op)?);
            a = num(match op {
                "*" => x * y,
                "/" => x / y,
                _ => x.rem_euclid(y),
            });
        }
    }
    fn pow(&mut self) -> Result<Value> {
        let a = self.unary()?;
        if self.eat("^") {
            let b = self.pow()?;
            return Ok(num(n(&a, "^")?.powf(n(&b, "^")?)));
        }
        Ok(a)
    }
    fn unary(&mut self) -> Result<Value> {
        if self.eat("-") {
            let a = self.unary()?;
            return Ok(num(-n(&a, "-")?));
        }
        if self.eat("!") {
            let a = self.unary()?;
            return Ok(Value::Bool(!truthy(&a)));
        }
        self.postfix()
    }
    fn postfix(&mut self) -> Result<Value> {
        let mut a = self.primary()?;
        loop {
            if self.eat(".") {
                // x[i].key (a plain a.b.c is one name)
                let k = match self.t.get(self.i) {
                    Some(Tok::Id(k)) => k.clone(),
                    t => bail!("expected a key after `.`, got {t:?}"),
                };
                self.i += 1;
                for p in k.split('.') {
                    a = a.get(p).cloned().unwrap_or(Value::Null);
                }
                continue;
            }
            if !self.eat("[") {
                break;
            }
            let k = self.ternary()?;
            self.expect("]")?;
            a = match (&a, &k) {
                (Value::Array(v), _) => v.get(n(&k, "index")? as usize).cloned().unwrap_or(Value::Null),
                (Value::Object(o), Value::String(s)) => o.get(s).cloned().unwrap_or(Value::Null),
                (Value::Null, _) => Value::Null,
                _ => bail!("cannot index {a} with {k}"),
            };
        }
        Ok(a)
    }
    fn primary(&mut self) -> Result<Value> {
        let t = self.t.get(self.i).cloned().context("expression ends early")?;
        self.i += 1;
        match t {
            Tok::Num(x) => Ok(num(x)),
            Tok::Str(s) => Ok(Value::String(s)),
            Tok::Op("(") => {
                let v = self.ternary()?;
                self.expect(")")?;
                Ok(v)
            }
            Tok::Id(id) => {
                match id.as_str() {
                    "true" => return Ok(Value::Bool(true)),
                    "false" => return Ok(Value::Bool(false)),
                    "null" => return Ok(Value::Null),
                    _ => {}
                }
                if self.eat("(") {
                    let mut args = vec![];
                    if !self.eat(")") {
                        loop {
                            args.push(self.ternary()?);
                            if self.eat(")") {
                                break;
                            }
                            self.expect(",")?;
                        }
                    }
                    return call(&id, &args);
                }
                // a.b.c: nested config keys
                let mut parts = id.split('.');
                let mut v = self.env.vals.get(parts.next().unwrap()).cloned().unwrap_or(Value::Null);
                for p in parts {
                    v = v.get(p).cloned().unwrap_or(Value::Null);
                }
                Ok(v)
            }
            t => bail!("unexpected {t:?}"),
        }
    }
}

fn eq(a: &Value, b: &Value) -> bool {
    match (num_of(a), num_of(b)) {
        (Some(x), Some(y)) if !a.is_boolean() && !b.is_boolean() => x == y,
        _ => a == b,
    }
}

fn call(f: &str, a: &[Value]) -> Result<Value> {
    let x = |i: usize| a.get(i).map_or(Err(anyhow!("{f}: missing argument")), |v| n(v, f));
    Ok(match f {
        "sqrt" => num(x(0)?.sqrt()),
        "abs" => num(x(0)?.abs()),
        "int" => num(x(0)?.trunc()),
        "min" => num(x(0)?.min(x(1)?)),
        "max" => num(x(0)?.max(x(1)?)),
        // the value as bfloat16 holds it (round to nearest even): a model run in bf16 sees this constant
        "bf16" => {
            let b = (x(0)? as f32).to_bits();
            let r = b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000;
            num(f32::from_bits(r) as f64)
        }
        // has(list, x): x is in the list (a missing list has nothing)
        "has" => match a.first() {
            Some(Value::Array(v)) => Value::Bool(v.iter().any(|y| a.get(1).is_some_and(|x| eq(x, y)))),
            Some(Value::Null) | None => Value::Bool(false),
            Some(o) => bail!("has: {o} is not a list"),
        },
        "len" => match a.first() {
            Some(Value::Array(v)) => num(v.len() as f64),
            Some(Value::String(s)) => num(s.len() as f64),
            _ => bail!("len: not a list"),
        },
        _ => bail!("unknown function {f}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expressions() {
        let cfg: Value = serde_json::json!({"text_config": {"hidden_size": 64, "num_attention_heads": 4, "rope_parameters": {"rope_theta": 1e4},
            "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 8}, "tie_word_embeddings": true});
        let a = Arch::parse(r#"{"name":"t","vars":{"H":"hidden_size","HD":"head_dim ?? H / num_attention_heads"},"tensors":{},"layer":[]}"#).unwrap();
        let e = a.env(&cfg).unwrap();
        assert_eq!(e.num_of("HD").unwrap(), 16.0);
        assert_eq!(e.num_of("rope_parameters.rope_theta").unwrap(), 1e4);
        assert!(truthy(&e.eval("tie_word_embeddings").unwrap()));
        let l0 = e.with_layer(0);
        assert_eq!(l0.num_of("layer_types[l] == 'sliding_attention' ? sliding_window : 0").unwrap(), 8.0);
        assert_eq!(e.with_layer(1).num_of("layer_types[l] == 'sliding_attention' ? sliding_window : 0").unwrap(), 0.0);
        assert_eq!(e.num_of("2 ^ 3 ^ 2").unwrap(), 512.0);
        assert_eq!(e.num_of("-2 * 3 + 7 % 4").unwrap(), -3.0);
        assert_eq!(e.num_of("missing ?? 5").unwrap(), 5.0);
        assert_eq!(e.num_of("bf16(sqrt(3072))").unwrap(), 55.5);
        assert!(e.num_of("missing + 1").is_err());
        assert_eq!(e.num_of("1e-6 * 1e6").unwrap(), 1.0);
        assert!(truthy(&e.eval("has(layer_types, 'full_attention')").unwrap()));
        assert!(!truthy(&e.eval("has(nothing, 3)").unwrap()));
        let cfg2: Value = serde_json::json!({"rope_parameters": {"full_attention": {"rope_theta": 1e6, "x": {"y": 2}}}, "lt": ["full_attention"]});
        let e2 = a.env(&cfg2).unwrap_err(); // H is missing in this config
        let _ = e2;
        let e3 = Env { vals: cfg2.as_object().unwrap().clone() }.with_layer(0);
        assert_eq!(e3.num_of("rope_parameters[lt[l]].rope_theta").unwrap(), 1e6);
        assert_eq!(e3.num_of("rope_parameters[lt[l]].x.y").unwrap(), 2.0);
        assert_eq!(e3.num_of(".5 + 1.5").unwrap(), 2.0);
        let op: Map<String, Value> = serde_json::from_str(r#"{"style":"half","s2":"'interleaved'","act":"hidden_act ?? 'silu'","sc":"rope_scaling.type"}"#).unwrap();
        assert_eq!(e.word(&op, "style", "x").unwrap(), "half");
        assert_eq!(e.word(&op, "s2", "x").unwrap(), "interleaved");
        assert_eq!(e.word(&op, "act", "x").unwrap(), "silu");
        assert_eq!(e.word(&op, "sc", "default").unwrap(), "default");
        assert_eq!(e.word(&op, "absent", "rms").unwrap(), "rms");
    }
}
