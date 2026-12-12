import { useState } from "react";
import { ReleaseNoteModal, type ReleaseNote } from "virtual:mires";

export function App() {
  const [notes, setNotes] = useState<ReleaseNote[]>([]);

  return (
    <main style={{ fontFamily: "system-ui, sans-serif", maxWidth: 680, margin: "2rem auto", padding: "0 1rem" }}>
      <h1>Mires Bidirectional React + npm Interop</h1>

      <ReleaseNoteModal
        defaultTag="v0.2.0"
        onPublish={(note) => setNotes((prev) => [note, ...prev])}
      >
        <p style={{ color: "#475569" }}>
          This modal is written in Rust (`#[component(export)]`), composes real{" "}
          <code>@radix-ui/react-dialog</code> and <code>lucide-react</code> components generated via{" "}
          <code>cargo mires bindgen --react</code>, and renders inside TSX with strict end-to-end types.
        </p>
      </ReleaseNoteModal>

      <section style={{ marginTop: "2rem" }}>
        <h2>Published Notes ({notes.length})</h2>
        {notes.length === 0 ? (
          <p style={{ color: "#64748b" }}>No release notes published yet.</p>
        ) : (
          <ul>
            {notes.map((note, idx) => (
              <li key={`${note.tag}-${idx}`} style={{ marginBottom: "1rem" }}>
                <strong>{note.tag}</strong> — {note.summary}
                {note.highlights.length > 0 && (
                  <ul>
                    {note.highlights.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>
    </main>
  );
}
