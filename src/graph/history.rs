use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::GraphDoc;

pub struct HistoryStack {
    past: VecDeque<GraphDoc>,
    future: Vec<GraphDoc>,
    max_depth: usize,
    pending: Option<(Instant, GraphDoc)>,
}

impl Default for HistoryStack {
    fn default() -> Self {
        Self::new(64)
    }
}

impl HistoryStack {
    pub fn new(max_depth: usize) -> Self {
        Self {
            past: VecDeque::new(),
            future: Vec::new(),
            max_depth: max_depth.max(4),
            pending: None,
        }
    }

    pub fn clear(&mut self) {
        self.past.clear();
        self.future.clear();
        self.pending = None;
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty() || self.pending.is_some()
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub fn undo_len(&self) -> usize {
        self.past.len() + usize::from(self.pending.is_some())
    }

    fn push_past(&mut self, doc: GraphDoc) {
        if self.past.len() >= self.max_depth {
            self.past.pop_front();
        }
        self.past.push_back(doc);
    }

    /// Push a discrete action snapshot (add/delete/connect/disconnect/preset/group).
    pub fn push_discrete(&mut self, before: GraphDoc) {
        if let Some((_, pending_doc)) = self.pending.take() {
            self.push_past(pending_doc);
        }
        self.push_past(before);
        self.future.clear();
    }

    /// Coalesce continuous edits (e.g. slider drags) into a single undo entry.
    pub fn record_continuous(&mut self, before: &GraphDoc) {
        let now = Instant::now();
        match &mut self.pending {
            Some((ts, _)) => {
                *ts = now;
            }
            None => {
                self.pending = Some((now, before.clone()));
            }
        }
    }

    /// Commit any pending coalesced edit once the pointer is released or idle timeout elapses.
    pub fn flush_continuous(&mut self, pointer_down: bool) {
        if let Some((ts, _)) = &self.pending {
            let expired = ts.elapsed() > Duration::from_millis(600);
            if !pointer_down || expired {
                if let Some((_, doc)) = self.pending.take() {
                    self.push_past(doc);
                    self.future.clear();
                }
            }
        }
    }

    pub fn undo(&mut self, current: &mut GraphDoc) -> bool {
        if let Some((_, doc)) = self.pending.take() {
            self.push_past(doc);
        }
        let Some(prev) = self.past.pop_back() else {
            return false;
        };
        let cur = std::mem::replace(current, prev);
        self.future.push(cur);
        true
    }

    pub fn redo(&mut self, current: &mut GraphDoc) -> bool {
        self.pending = None;
        let Some(next) = self.future.pop() else {
            return false;
        };
        let cur = std::mem::replace(current, next);
        self.push_past(cur);
        true
    }
}
