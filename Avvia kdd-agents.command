#!/bin/zsh
# Doppio clic dal Finder: avvia la pagina locale di kdd-agents e la apre nel browser.
# La pagina resta attiva finché questa finestra del Terminale è aperta (Ctrl+C per fermarla).
cd "${0:A:h}" || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "uv non trovato: installalo come spiegato nel README, poi riprova."
  read -k 1 "?Premi un tasto per chiudere."
  exit 1
fi
exec uv run python cli.py ui
