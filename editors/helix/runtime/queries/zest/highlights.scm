; inherits: zig

; Zest-specific keywords and bindings layered on top of Helix's Zig grammar
; (tree-sitter-grammars/tree-sitter-zig).
((identifier) @keyword.storage.type
  (#eq? @keyword.storage.type "interface"))

((identifier) @variable.builtin
  (#eq? @variable.builtin "Self"))
