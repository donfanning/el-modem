//! V.42bis data compression: a character at a time through the dictionary, compiled. `v42bis.py` is the same in Python
//! and says what each step is for; the section numbers are the Recommendation's. All integers: both give the same.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::collections::HashMap;

const ETM: u32 = 0; // control codewords (9.1, Table 2)
const FLUSH: u32 = 1;
const STEPUP: u32 = 2;
const ECM: u8 = 0; // transparent mode command codes
const EID: u8 = 1;
const RESET: u8 = 2;
const N6: u32 = 3;
const N5: u32 = 256 + N6; // first dictionary entry used for a string
const ESC_STEP: u8 = 51;

/// The tree of 6: a root for every character, then N5..N2-1 for strings; counter C1 (6.5).
struct Dictionary {
    n7: u32,
    nodes: Vec<Node>,
    child: HashMap<(u32, u8), u32>,
    c1: u32,
}

#[derive(Clone, Copy, Default)]
struct Node {
    parent: Option<u32>,
    char: u8,
    length: u32,
    children: u32,
    in_use: bool,
}

fn root(char: u8) -> u32 {
    N6 + u32::from(char)
}

/// What 10 a) and b) allow, and what the tables here are made for.
fn check(n2: u32, n7: u32) -> PyResult<()> {
    if (512..=65535).contains(&n2) && (6..=250).contains(&n7) {
        return Ok(());
    }
    Err(PyValueError::new_err(
        "V.42bis: N2 from 512 to 65535, N7 from 6 to 250",
    ))
}

impl Dictionary {
    fn new(n2: u32, n7: u32) -> Self {
        let mut new = Self {
            n7,
            nodes: vec![Node::default(); n2 as usize],
            child: HashMap::new(),
            c1: N5,
        };
        new.reset();
        new
    }

    fn reset(&mut self) {
        self.child.clear();
        self.nodes.fill(Node::default());
        for char in 0..=255 {
            self.nodes[root(char) as usize] = Node {
                char,
                length: 1,
                in_use: true,
                ..Node::default()
            };
        }
        self.c1 = N5;
    }

    fn at(&mut self, node: u32) -> &mut Node {
        &mut self.nodes[node as usize]
    }

    /// 6.4: `char` after the string `parent` as a new entry, unless that is too long or there already; then 6.5.
    fn add(&mut self, parent: u32, char: u8) -> Option<u32> {
        let length = self.at(parent).length + 1;
        if length > self.n7 || self.child.contains_key(&(parent, char)) {
            return None;
        }
        let new = self.c1;
        *self.at(new) = Node {
            parent: Some(parent),
            char,
            length,
            children: 0,
            in_use: true,
        };
        self.child.insert((parent, char), new);
        self.at(parent).children += 1;
        loop {
            self.c1 += 1;
            if self.c1 as usize >= self.nodes.len() {
                self.c1 = N5;
            }
            let next = self.nodes[self.c1 as usize];
            if next.in_use && next.children > 0 {
                continue;
            }
            if let (true, Some(parent)) = (next.in_use, next.parent) {
                self.child.remove(&(parent, next.char)); // a leaf: its place is free now
                self.at(parent).children -= 1;
                let free = self.c1;
                self.at(free).in_use = false;
            }
            return Some(new);
        }
    }

    /// Where the string `node` goes on with `char`; not into the entry made last, which the other side has not yet.
    fn longer(&self, node: u32, char: u8, last: Option<u32>) -> Option<u32> {
        let next = self.child.get(&(node, char)).copied();
        next.filter(|_| next != last)
    }
}

#[pyclass]
struct V42bisEncoder {
    d: Dictionary,
    auto: bool,
    bits: Vec<u8>,
    acc: u64,
    nbits: u32,
    c2: u32,
    c3: u32,
    #[pyo3(get, set)]
    compressed: bool,
    #[pyo3(get)]
    escape: u8,
    cur: Option<u32>,
    last: Option<u32>,
    deferred: Option<u32>,
    win_chars: u32,
    win_bits: u32,
    out: Vec<u8>,
}

impl V42bisEncoder {
    fn put(&mut self, value: u32, width: u32) {
        self.acc |= u64::from(value) << self.nbits;
        self.nbits += width;
        while self.nbits >= 8 {
            self.bits.push(self.acc as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    fn align(&mut self) {
        if self.nbits > 0 {
            self.bits.push(self.acc as u8);
            self.acc = 0;
            self.nbits = 0;
        }
    }

    fn codeword(&mut self, word: u32) {
        while word >= self.c3 {
            self.put(STEPUP, self.c2);
            self.c2 += 1;
            self.c3 *= 2;
        }
        self.put(word, self.c2);
    }

    fn cost(&self, word: u32) -> u32 {
        let (mut c2, mut c3, mut bits) = (self.c2, self.c3, 0);
        while word >= c3 {
            bits += c2;
            c2 += 1;
            c3 *= 2;
        }
        bits + c2
    }

    /// The character goes out as it is, or only moves the escape character where a codeword stands for it.
    fn sent(&mut self, char: u8) {
        if !self.compressed {
            self.out.push(char);
        }
        if char == self.escape {
            if !self.compressed {
                self.out.push(EID);
            }
            self.escape = self.escape.wrapping_add(ESC_STEP);
        }
    }

    fn drain(&mut self) {
        self.out.append(&mut self.bits);
    }

    fn char(&mut self, char: u8) {
        let Some(cur) = self.cur else {
            if let Some(deferred) = self.deferred.take() {
                self.last = self.d.add(deferred, char);
            }
            self.cur = Some(root(char));
            return self.sent(char);
        };
        if let Some(next) = self.d.longer(cur, char, self.last) {
            self.cur = Some(next);
            return self.sent(char);
        }
        self.win_bits += self.cost(cur);
        self.win_chars += self.d.at(cur).length;
        if self.compressed {
            self.codeword(cur);
        }
        self.last = self.d.add(cur, char);
        if self.turns() {
            if self.compressed {
                self.leave_compressed();
            } else {
                self.out.extend([self.escape, ECM]);
                self.compressed = true;
            }
        }
        self.sent(char);
        self.cur = Some(root(char));
        if self.compressed {
            self.drain();
        }
    }

    fn leave_compressed(&mut self) {
        self.put(ETM, self.c2);
        self.align();
        self.drain();
        self.compressed = false;
    }

    /// 7.8: whether the other mode would have taken less, over a window.
    fn turns(&mut self) -> bool {
        if !self.auto || self.win_chars < 128 {
            return false;
        }
        let (raw, used) = (f64::from(8 * self.win_chars), f64::from(self.win_bits));
        self.win_chars = 0;
        self.win_bits = 0;
        if self.compressed {
            used > raw * 1.05
        } else {
            used < raw * 0.9
        }
    }
}

impl V42bisEncoder {
    fn fresh(n2: u32, n7: u32, auto_switch: bool) -> Self {
        Self {
            d: Dictionary::new(n2, n7),
            auto: auto_switch,
            bits: Vec::new(),
            acc: 0,
            nbits: 0,
            c2: 9,
            c3: 512,
            compressed: false,
            escape: 0,
            cur: None,
            last: None,
            deferred: None,
            win_chars: 0,
            win_bits: 0,
            out: Vec::new(),
        }
    }
}

#[pymethods]
impl V42bisEncoder {
    #[new]
    #[pyo3(signature = (n2, n7, auto_switch = true))]
    fn new(n2: u32, n7: u32, auto_switch: bool) -> PyResult<Self> {
        check(n2, n7)?;
        Ok(Self::fresh(n2, n7, auto_switch))
    }

    fn init(&mut self) {
        let mut d = std::mem::replace(&mut self.d, Dictionary::new(0x200, 6));
        d.reset();
        *self = Self {
            d,
            ..Self::fresh(0x200, 6, self.auto)
        };
    }

    fn request_reset<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        if self.compressed {
            if let Some(cur) = self.cur {
                self.codeword(cur);
            }
            self.leave_compressed();
        }
        self.out.extend([self.escape, RESET]);
        let wire = PyBytes::new(py, &self.out);
        self.init();
        wire
    }

    fn compress<'py>(&mut self, py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes> {
        for char in data {
            self.char(*char);
        }
        if self.compressed {
            self.drain();
        }
        let out = PyBytes::new(py, &self.out);
        self.out.clear();
        out
    }

    fn flush<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        if self.compressed {
            if let Some(cur) = self.cur.take() {
                self.codeword(cur);
                self.deferred = Some(cur);
            }
            if self.nbits > 0 {
                self.put(FLUSH, self.c2);
                self.align();
            }
            self.drain();
        }
        let out = PyBytes::new(py, &self.out);
        self.out.clear();
        out
    }

    #[getter]
    fn c1(&self) -> u32 {
        self.d.c1
    }
}

#[pyclass]
struct V42bisDecoder {
    d: Dictionary,
    n1: u32,
    c2: u32,
    c3: u32,
    #[pyo3(get, set)]
    compressed: bool,
    #[pyo3(get)]
    escape: u8,
    esc_seen: bool,
    cur: Option<u32>,
    last: Option<u32>,
    pending: Option<u32>,
    acc: u64,
    nbits: u32,
}

impl V42bisDecoder {
    fn passed(&mut self, char: u8) {
        if char == self.escape {
            self.escape = self.escape.wrapping_add(ESC_STEP);
        }
    }

    fn data(&mut self, char: u8, out: &mut Vec<u8>) {
        out.push(char);
        let Some(cur) = self.cur else {
            if let Some(pending) = self.pending.take() {
                self.last = self.d.add(pending, char);
            }
            self.cur = Some(root(char));
            return;
        };
        self.cur = self.d.longer(cur, char, self.last).or_else(|| {
            self.last = self.d.add(cur, char);
            Some(root(char))
        });
    }

    fn octet(&mut self, octet: u8, out: &mut Vec<u8>) -> Result<(), String> {
        if !self.esc_seen {
            if octet == self.escape {
                self.esc_seen = true;
            } else {
                self.data(octet, out);
            }
            return Ok(());
        }
        self.esc_seen = false;
        match octet {
            EID => {
                self.data(self.escape, out);
                self.passed(self.escape);
            }
            ECM => {
                self.compressed = true;
                self.pending = self.cur.take();
                self.acc = 0;
                self.nbits = 0;
            }
            RESET => self.reset(),
            _ => return Err(format!("reserved command code {octet}")),
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.d.reset();
        self.c2 = 9;
        self.c3 = 512;
        self.compressed = false;
        self.escape = 0;
        self.esc_seen = false;
        self.cur = None;
        self.last = None;
        self.pending = None;
        self.acc = 0;
        self.nbits = 0;
    }

    fn take(&mut self, width: u32) -> u32 {
        let value = self.acc & ((1 << width) - 1);
        self.acc >>= width;
        self.nbits -= width;
        value as u32
    }

    fn codewords(&mut self, out: &mut Vec<u8>) -> Result<(), String> {
        while self.compressed && self.nbits >= self.c2 {
            match self.take(self.c2) {
                ETM => {
                    self.take(self.nbits % 8);
                    self.compressed = false;
                    self.cur = None;
                    while self.nbits >= 8 {
                        let octet = self.take(8) as u8;
                        self.octet(octet, out)?;
                        if self.compressed {
                            break;
                        }
                    }
                    return Ok(());
                }
                FLUSH => {
                    self.take(self.nbits % 8);
                }
                STEPUP => {
                    if self.c2 + 1 > self.n1 {
                        return Err("STEPUP beyond the maximum codeword size".into());
                    }
                    self.c2 += 1;
                    self.c3 *= 2;
                }
                word => self.string(word, out)?,
            }
        }
        Ok(())
    }

    fn string(&mut self, word: u32, out: &mut Vec<u8>) -> Result<(), String> {
        let known = |d: &Dictionary| {
            word != d.c1 && d.nodes.get(word as usize).is_some_and(|node| node.in_use)
        };
        let gone = || Err(format!("codeword {word} is empty or equals C1"));
        if !known(&self.d) {
            return gone();
        }
        let start = out.len();
        let mut node = Some(word);
        while let Some(at) = node {
            out.push(self.d.at(at).char);
            node = self.d.at(at).parent;
        }
        out[start..].reverse();
        if let Some(pending) = self.pending {
            self.d.add(pending, out[start]);
            if !known(&self.d) {
                return gone();
            }
        }
        self.pending = Some(word);
        for &char in &out[start..] {
            self.passed(char);
        }
        Ok(())
    }
}

#[pymethods]
impl V42bisDecoder {
    #[new]
    fn new(n2: u32, n7: u32) -> PyResult<Self> {
        check(n2, n7)?;
        let mut new = Self {
            d: Dictionary::new(n2, n7),
            n1: (n2 - 1).ilog2() + 1,
            c2: 0,
            c3: 0,
            compressed: false,
            escape: 0,
            esc_seen: false,
            cur: None,
            last: None,
            pending: None,
            acc: 0,
            nbits: 0,
        };
        new.reset();
        Ok(new)
    }

    fn init(&mut self) {
        self.reset();
    }

    fn decompress<'py>(&mut self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = Vec::with_capacity(4 * data.len());
        for octet in data {
            if self.compressed {
                self.acc |= u64::from(*octet) << self.nbits;
                self.nbits += 8;
                self.codewords(&mut out)
            } else {
                self.octet(*octet, &mut out)
            }
            .or_else(|what| {
                let kind = py.import("v42bis")?.getattr("V42bisError")?;
                Err(PyErr::from_value(kind.call1((what,))?))
            })?;
        }
        Ok(PyBytes::new(py, &out))
    }

    #[getter]
    fn c1(&self) -> u32 {
        self.d.c1
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<V42bisEncoder>()?;
    module.add_class::<V42bisDecoder>()
}
