"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState, type FormEvent } from "react";
import { fmtDateLabel } from "@/lib/debriefs";
import {
  addCustomQuestion,
  loadQuestionBank,
  removeBankQuestion,
  setRetryQueue,
  toggleQuestionBookmark,
  type BankQuestion,
} from "@/lib/questions";

const MAX_SELECT = 5;

export default function RetryQuestionsPage() {
  const router = useRouter();
  const [items, setItems] = useState<BankQuestion[] | null>(null);
  const [search, setSearch] = useState("");
  const [filterTab, setFilterTab] = useState<"all" | "bookmarked">("all");
  const [roleFilter, setRoleFilter] = useState("all");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  const [addOpen, setAddOpen] = useState(false);
  const [newText, setNewText] = useState("");
  const [newRole, setNewRole] = useState("");

  useEffect(() => {
    setItems(loadQuestionBank());
  }, []);

  const list = items ?? [];
  const bookmarkedCount = useMemo(
    () => list.filter((q) => q.bookmarked).length,
    [list]
  );

  const roles = useMemo(() => {
    const set = new Set<string>();
    for (const q of list) {
      if (q.role) set.add(q.role);
    }
    return Array.from(set).sort((a, b) => a.localeCompare(b));
  }, [list]);

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase();
    return list.filter((q) => {
      if (filterTab === "bookmarked" && !q.bookmarked) return false;
      if (roleFilter !== "all" && q.role !== roleFilter) return false;
      if (
        query &&
        !q.text.toLowerCase().includes(query) &&
        !q.role.toLowerCase().includes(query)
      ) {
        return false;
      }
      return true;
    });
  }, [list, filterTab, roleFilter, search]);

  const selectedItems = useMemo(
    () => list.filter((q) => selectedIds.includes(q.id)),
    [list, selectedIds]
  );

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= MAX_SELECT) return prev;
      return [...prev, id];
    });
  };

  const handleToggleBookmark = (q: BankQuestion) => {
    setItems(toggleQuestionBookmark(q.text, q.role));
  };

  const handleRemove = (q: BankQuestion) => {
    setItems(removeBankQuestion(q.id));
    setSelectedIds((prev) => prev.filter((id) => id !== q.id));
  };

  const handleAddCustom = (e: FormEvent) => {
    e.preventDefault();
    const cleaned = newText.trim();
    if (!cleaned) return;
    setItems(addCustomQuestion(cleaned, newRole.trim()));
    setNewText("");
    setNewRole("");
    setAddOpen(false);
  };

  const startSingleRetry = (q: BankQuestion) => {
    setRetryQueue({ questions: [q.text], role: q.role });
    router.push("/practice");
  };

  const startSelectedRetry = () => {
    if (selectedItems.length === 0) return;
    const distinctRoles = new Set(selectedItems.map((q) => q.role).filter(Boolean));
    const commonRole = distinctRoles.size === 1 ? Array.from(distinctRoles)[0] : "";
    setRetryQueue({
      questions: selectedItems.map((q) => q.text),
      role: commonRole,
    });
    router.push("/practice");
  };

  return (
    <div className="dash">
      <header className="dash-head dash-head-row">
        <div>
          <h1 className="room-h1">
            Drill the ones that <em>matter.</em>
          </h1>
          <p className="qb-lede">
            New interviews stay varied automatically. Save or pick past questions here whenever you want to practice a specific answer again.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-solid"
          onClick={() => setAddOpen((v) => !v)}
        >
          {addOpen ? "Close" : "+ Add custom question"}
        </button>
      </header>

      {addOpen && (
        <form className="qb-add-card" onSubmit={handleAddCustom}>
          <div className="qb-add-grid">
            <div className="field" style={{ marginTop: 0 }}>
              <label htmlFor="custom-q-text">Question to practice</label>
              <textarea
                id="custom-q-text"
                className="st-textarea"
                rows={2}
                placeholder="e.g. Walk me through a bug that slipped into production and how you changed your testing."
                value={newText}
                onChange={(e) => setNewText(e.target.value)}
                required
              />
            </div>
            <div className="field" style={{ marginTop: 0 }}>
              <label htmlFor="custom-q-role">Role or topic (optional)</label>
              <input
                id="custom-q-role"
                type="text"
                placeholder="e.g. Backend engineer"
                value={newRole}
                onChange={(e) => setNewRole(e.target.value)}
              />
            </div>
          </div>
          <div className="button-row" style={{ marginTop: 14 }}>
            <button type="submit" className="btn btn-solid">
              Save question
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => setAddOpen(false)}
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {items !== null && list.length === 0 ? (
        <section className="dash-start" style={{ marginTop: 32 }}>
          <div>
            <h2>No saved questions yet</h2>
            <p>
              Finish a practice interview or add your own custom question above to build your retry list.
            </p>
          </div>
          <Link href="/practice" className="btn btn-solid">
            Start an interview
          </Link>
        </section>
      ) : (
        <>
          <div className="qb-toolbar">
            <input
              type="search"
              className="qb-search"
              placeholder="Search questions or role…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              aria-label="Search questions"
            />
            <div className="qb-filters">
              <button
                type="button"
                className={`vc-mode-pill${filterTab === "all" ? " active" : ""}`}
                onClick={() => setFilterTab("all")}
              >
                All ({list.length})
              </button>
              <button
                type="button"
                className={`vc-mode-pill${filterTab === "bookmarked" ? " active" : ""}`}
                onClick={() => setFilterTab("bookmarked")}
              >
                Bookmarked ({bookmarkedCount})
              </button>
              {roles.length > 1 && (
                <select
                  className="ac-select qb-role-select"
                  value={roleFilter}
                  onChange={(e) => setRoleFilter(e.target.value)}
                  aria-label="Filter by role"
                >
                  <option value="all">All roles</option>
                  {roles.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          {selectedItems.length > 0 && (
            <div className="qb-select-bar">
              <span>
                <strong>{selectedItems.length}</strong> selected (max {MAX_SELECT})
              </span>
              <div className="qb-select-actions">
                <button
                  type="button"
                  className="st-text-btn"
                  onClick={() => setSelectedIds([])}
                >
                  Clear
                </button>
                <button
                  type="button"
                  className="btn btn-solid"
                  onClick={startSelectedRetry}
                >
                  Practice selected ({selectedItems.length})
                </button>
              </div>
            </div>
          )}

          {filtered.length === 0 ? (
            <p className="dash-empty" style={{ marginTop: 18 }}>
              No questions match this filter.
            </p>
          ) : (
            <ul className="qb-list">
              {filtered.map((q) => {
                const checked = selectedIds.includes(q.id);
                const disableCheck = !checked && selectedIds.length >= MAX_SELECT;
                return (
                  <li key={q.id} className={`qb-card${checked ? " selected" : ""}`}>
                    <label className="qb-check-wrap" title="Select for multi-question drill">
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={disableCheck}
                        onChange={() => toggleSelect(q.id)}
                        aria-label={`Select question: ${q.text}`}
                      />
                    </label>

                    <div className="qb-main">
                      <p className="qb-question">{q.text}</p>
                      <div className="qb-meta">
                        <span className="qb-role-tag">{q.role}</span>
                        {q.custom && <span className="qb-custom-tag">Custom</span>}
                        {q.attempts > 0 && (
                          <span>
                            Practiced {q.attempts}×
                            {q.lastPracticedAt ? ` · Last ${fmtDateLabel(q.lastPracticedAt)}` : ""}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="qb-actions">
                      <button
                        type="button"
                        className={`qb-star${q.bookmarked ? " active" : ""}`}
                        onClick={() => handleToggleBookmark(q)}
                        aria-pressed={q.bookmarked}
                        title={q.bookmarked ? "Remove bookmark" : "Bookmark to drill later"}
                      >
                        {q.bookmarked ? "★ Saved" : "☆ Save"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost qb-retry-btn"
                        onClick={() => startSingleRetry(q)}
                      >
                        Retry
                      </button>
                      <button
                        type="button"
                        className="qb-remove"
                        onClick={() => handleRemove(q)}
                        aria-label={`Remove question: ${q.text}`}
                        title="Remove from retry list"
                      >
                        ×
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </>
      )}
    </div>
  );
}
