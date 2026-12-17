use std::collections::BTreeMap;

use egui_snarl::NodeId;

use crate::graph::schema::{ParamKind, ParamValue, TerrainNodeMeta};
use crate::graph::GraphDoc;

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Num(f32),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            '*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            '/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            '^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let v: f32 = s
                    .parse()
                    .map_err(|_| format!("Invalid numeric literal '{s}'"))?;
                tokens.push(Token::Num(v));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                tokens.push(Token::Ident(s));
            }
            other => return Err(format!("Unexpected character '{other}' in expression")),
        }
    }
    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    vars: &'a BTreeMap<String, f32>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<&Token> {
        let t = self.tokens.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_expr(&mut self) -> Result<f32, String> {
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.next();
                    lhs += self.parse_term()?;
                }
                Token::Minus => {
                    self.next();
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f32, String> {
        let mut lhs = self.parse_power()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    self.next();
                    lhs *= self.parse_power()?;
                }
                Token::Slash => {
                    self.next();
                    let rhs = self.parse_power()?;
                    if rhs.abs() < 1e-8 {
                        return Err("Division by zero".to_string());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f32, String> {
        let base = self.parse_unary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.next();
            let exp = self.parse_power()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<f32, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.next();
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f32, String> {
        let Some(tok) = self.next().cloned() else {
            return Err("Unexpected end of expression".to_string());
        };
        match tok {
            Token::Num(v) => Ok(v),
            Token::LParen => {
                let v = self.parse_expr()?;
                if !matches!(self.next(), Some(Token::RParen)) {
                    return Err("Missing closing ')'".to_string());
                }
                Ok(v)
            }
            Token::Ident(name) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Token::RParen)) {
                        return Err(format!("Missing ')' after function {name}"));
                    }
                    eval_builtin(&name, &args)
                } else {
                    self.vars
                        .get(&name)
                        .copied()
                        .ok_or_else(|| format!("Unknown variable '{name}'"))
                }
            }
            other => Err(format!("Unexpected token {other:?}")),
        }
    }
}

fn eval_builtin(name: &str, args: &[f32]) -> Result<f32, String> {
    let check_arity = |n: usize| -> Result<(), String> {
        if args.len() != n {
            Err(format!("Function {name}() expects {n} args, got {}", args.len()))
        } else {
            Ok(())
        }
    };
    match name {
        "min" => {
            check_arity(2)?;
            Ok(args[0].min(args[1]))
        }
        "max" => {
            check_arity(2)?;
            Ok(args[0].max(args[1]))
        }
        "clamp" => {
            check_arity(3)?;
            Ok(args[0].clamp(args[1].min(args[2]), args[1].max(args[2])))
        }
        "abs" => {
            check_arity(1)?;
            Ok(args[0].abs())
        }
        "sqrt" => {
            check_arity(1)?;
            Ok(args[0].max(0.0).sqrt())
        }
        "sin" => {
            check_arity(1)?;
            Ok(args[0].sin())
        }
        "cos" => {
            check_arity(1)?;
            Ok(args[0].cos())
        }
        "floor" => {
            check_arity(1)?;
            Ok(args[0].floor())
        }
        "ceil" => {
            check_arity(1)?;
            Ok(args[0].ceil())
        }
        _ => Err(format!("Unknown function '{name}'")),
    }
}

pub fn eval_expr(expr: &str, vars: &BTreeMap<String, f32>) -> Result<f32, String> {
    let tokens = tokenize(expr)?;
    if tokens.is_empty() {
        return Err("Empty expression".to_string());
    }
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        vars,
    };
    let val = parser.parse_expr()?;
    if parser.pos < parser.tokens.len() {
        return Err("Trailing tokens in expression".to_string());
    }
    if !val.is_finite() {
        return Err("Expression evaluated to non-finite value".to_string());
    }
    Ok(val)
}

pub fn expr_key(sheet: usize, node_id: NodeId, key: &str) -> String {
    format!("{sheet}:{}:{key}", node_id.0)
}

pub fn build_variable_env(doc: &GraphDoc) -> BTreeMap<String, f32> {
    let mut vars = doc.meta.variables.clone();
    vars.entry("world_width".to_string())
        .or_insert(doc.world_bounds.size_xz_m.x);
    vars.entry("world_height".to_string())
        .or_insert(doc.world_bounds.size_xz_m.y);
    vars.entry("height_range".to_string())
        .or_insert(doc.world_bounds.elevation_range_m());
    vars.entry("pi".to_string()).or_insert(std::f32::consts::PI);
    vars
}

pub fn resolve_graph_expressions(doc: &GraphDoc) -> GraphDoc {
    if doc.meta.param_exprs.is_empty() {
        return doc.clone();
    }
    let mut resolved = doc.clone();
    let vars = build_variable_env(doc);
    for (full_key, expr_str) in &doc.meta.param_exprs {
        let mut parts = full_key.splitn(3, ':');
        let (Some(s_str), Some(n_str), Some(param_key)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Ok(sheet), Ok(raw_nid)) = (s_str.parse::<usize>(), n_str.parse::<usize>()) else {
            continue;
        };
        let Ok(val) = eval_expr(expr_str, &vars) else {
            continue;
        };
        let nid = NodeId(raw_nid);
        if let Some(snarl) = resolved.snarl_at_mut(sheet) {
            if let Some(node) = snarl.get_node_mut(nid) {
                if let Some(desc) = node.param_schema().iter().find(|d| d.key == param_key) {
                    match desc.kind {
                        ParamKind::FloatRange { min, max, .. } => {
                            node.set_param(param_key, ParamValue::Float(val.clamp(min, max)));
                        }
                        ParamKind::IntRange { min, max, .. } => {
                            node.set_param(
                                param_key,
                                ParamValue::Int((val.round() as i64).clamp(min, max)),
                            );
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    resolved
}
