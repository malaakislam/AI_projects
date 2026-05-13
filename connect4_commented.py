"""
╔══════════════════════════════════════════════════════════════╗
║           Connect 4 AI Agent — Assignment 2                  ║
║           CCE: Artificial Intelligence Course                 ║
║           Alexandria National University                      ║
╠══════════════════════════════════════════════════════════════╣
║  Run:   python Connect_4_commented.py   (no pip installs)    ║
║                                                              ║
║  GUI Layout (3 panels side by side):                         ║
║    Left   → 6×7 game board (click any column to play)        ║
║    Middle → Live minimax search tree, redrawn each AI turn   ║
║    Right  → Heuristic board panel + last-move statistics     ║
║                                                              ║
║  Three AI algorithms are available:                          ║
║    1. Standard Minimax          — complete tree, no pruning  ║
║    2. Minimax + Alpha-Beta  ★   — same result, much faster   ║
║    3. Expected Minimax          — handles random placement    ║
║                                                              ║
║  Two heuristic evaluation functions are available:           ║
║    1. Basic    — fours + centre column + window scoring      ║
║    2. Advanced — fours + position table + windows            ║
║                  + mobility + double-threat bonus  ★         ║
╚══════════════════════════════════════════════════════════════╝
"""

# ── Standard library imports (no pip installs needed) ─────────
import tkinter as tk          # GUI framework
import math                   # math.inf for minimax bounds
import time                   # timing AI search duration
import copy                   # deep-copying the board for simulation
import csv                    # writing experiment results to file
import os                     # checking if CSV file already exists


# ══════════════════════════════════════════════════════════════
#  SECTION 1: CONSTANTS
#  All magic numbers live here. Changing ROWS/COLS automatically
#  resizes the entire game. Colours are hex strings for tkinter.
# ══════════════════════════════════════════════════════════════

# ── Board size ────────────────────────────────────────────────
ROWS, COLS       = 6, 7    # standard Connect 4 dimensions

# ── Cell contents (what is stored in each board[r][c]) ────────
EMPTY, HUMAN, AI = 0, 1, 2  # 0=no disc, 1=human(yellow), 2=AI(red)

# ── GUI pixel measurements ────────────────────────────────────
CELL   = 85                    # width and height of one board cell in pixels
RAD    = CELL // 2 - 5        # radius of each disc drawn on the canvas
BW     = COLS * CELL           # total board canvas width  (7 x 85 = 595px)
BH     = (ROWS + 1) * CELL    # board height (+1 row for the hover disc above)
TREE_W = 520                   # pixel width of the minimax tree panel (middle)
INFO_W = 360                   # pixel width of the info/heuristic panel (right)
WIN_W  = BW + TREE_W + INFO_W # total window width = all three panels combined
WIN_H  = BH + 44              # total window height = board + scorebar strip

# ── Colour palette (all colours defined once here) ────────────
CB    = "#0f0f1a"   # main window background (very dark navy)
CP    = "#161625"   # panel background (slightly lighter navy)
CBLU  = "#1a3a6e"   # board cell background (blue squares)
CE    = "#0a0a14"   # empty disc colour (nearly black circle)
CY    = "#f5c518"   # human player colour (yellow)
CR    = "#e63946"   # AI player colour (red)
CW    = "#f0f0f0"   # near-white text
CG    = "#6b7280"   # grey text (labels, subtitles)
CGR   = "#10b981"   # green (positive heuristic values, AI status)
CDARK = "#1e1e30"   # dark header bar background

# ── Colours for each node type in the GUI tree display ────────
# Each entry: "KIND" -> (background_hex, foreground_hex)
NODE_COLORS = {
    "MAX":    ("#1d4ed8", "#bfdbfe"),  # blue   -- AI's turn (maximising)
    "MIN":    ("#b91c1c", "#fecaca"),  # red    -- Human's turn (minimising)
    "CHANCE": ("#92400e", "#fde68a"),  # amber  -- probability-weighted node
    "LEAF":   ("#065f46", "#6ee7b7"),  # green  -- depth limit, heuristic called
    "PRUNED": ("#4c1d95", "#ddd6fe"),  # purple -- cut off by alpha-beta
}


# ══════════════════════════════════════════════════════════════
#  SECTION 2: BOARD HELPER FUNCTIONS
#  Pure functions that read or modify the board state.
#  They never touch the GUI -- they work only on the 2D list.
# ══════════════════════════════════════════════════════════════

def make_board():
    """
    Create and return a fresh empty board.
    Returns a 6x7 list-of-lists, every cell set to EMPTY (0).
    Called once when a new game starts.
    """
    return [[EMPTY] * COLS for _ in range(ROWS)]


def copy_board(b):
    """
    Return a completely independent deep copy of board b.
    Used before every simulated move during AI search so the
    real board is never modified by the look-ahead.
    """
    return copy.deepcopy(b)


def drop(b, r, c, p):
    """
    Place player p's disc at row r, column c on board b.
    Does NOT check validity -- callers must verify first.

    Args:
        b (list): the board to modify IN PLACE
        r (int):  row index (0 = top, 5 = bottom)
        c (int):  column index (0 = left, 6 = right)
        p (int):  HUMAN or AI
    """
    b[r][c] = p


def valid(b, c):
    """
    Return True if column c can accept another disc.
    A column is valid when it is within range AND its top cell is still empty.
    Gravity means discs stack from the bottom, so a full column has b[0][c] != EMPTY.

    Args:
        b (list): current board
        c (int):  column to check
    """
    return 0 <= c < COLS and b[0][c] == EMPTY


def valid_cols(b):
    """
    Return a list of all column indices where a disc can still be dropped.
    Used by every algorithm to enumerate possible moves.
    An empty list means the board is full -- game over.
    """
    return [c for c in range(COLS) if valid(b, c)]


def full(b):
    """
    Return True when every column is full (no valid moves left).
    This is the draw condition -- checked after every move.
    """
    return all(b[0][c] != EMPTY for c in range(COLS))


def next_row(b, c):
    """
    Find the lowest empty row in column c (simulates gravity).
    Scans from the bottom row upward and returns the first empty row index.
    Returns -1 if the column is completely full.

    Example: if rows 5 and 4 are occupied, returns row 3.
    """
    for r in range(ROWS - 1, -1, -1):   # start at row 5 (bottom), go up
        if b[r][c] == EMPTY:
            return r
    return -1   # column is full


def count_fours(b, p):
    """
    Count how many completed 4-in-a-rows player p currently has on the board.
    Checks all four directions: horizontal, vertical, diagonal down-right, diagonal down-left.
    Used both for heuristic scoring and for determining the winner at game end.

    Args:
        b (list): current board
        p (int):  player to count for (HUMAN or AI)
    Returns:
        int: number of completed fours found
    """
    n = 0

    # Horizontal: scan each row left to right
    # COLS-3 because the last valid starting column for a 4-window is col 3
    for r in range(ROWS):
        for c in range(COLS - 3):
            if all(b[r][c + i] == p for i in range(4)):
                n += 1

    # Vertical: scan each column top to bottom
    # ROWS-3 because a 4-window needs 4 rows
    for r in range(ROWS - 3):
        for c in range(COLS):
            if all(b[r + i][c] == p for i in range(4)):
                n += 1

    # Diagonal down-right: row increases, col increases
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            if all(b[r + i][c + i] == p for i in range(4)):
                n += 1

    # Diagonal down-left: row decreases, col increases
    # Start from row 3 (need 4 rows going upward)
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            if all(b[r - i][c + i] == p for i in range(4)):
                n += 1

    return n


# ══════════════════════════════════════════════════════════════
#  SECTION 3: HEURISTIC EVALUATION FUNCTIONS
#
#  A heuristic assigns a numeric score to any board position.
#  Positive score  -> position is good for AI
#  Negative score  -> position is good for Human
#  Higher absolute value -> stronger advantage
#
#  The heuristic is called ONLY at leaf nodes (depth limit).
#  The algorithm uses these scores to decide which move is best.
# ══════════════════════════════════════════════════════════════

# ── Position weight table (used by heuristic_advanced only) ───
# Each cell has a fixed value based on how many 4-in-a-rows
# it can participate in. Centre cells are most valuable.
#
#   1  2  3  4  3  2  1   <- row 0 (top, weakest)
#   2  3  5  6  5  3  2
#   3  5  7  8  7  5  3
#   3  5  7  8  7  5  3   <- middle rows: highest weights
#   2  3  5  6  5  3  2
#   1  2  3  4  3  2  1   <- row 5 (bottom, weakest)
#
# A disc in the very centre (rows 2-3, col 3) has weight 8.
# A disc in any corner has weight 1 (least valuable).
_POS = [
    [1, 2, 3, 4, 3, 2, 1],
    [2, 3, 5, 6, 5, 3, 2],
    [3, 5, 7, 8, 7, 5, 3],
    [3, 5, 7, 8, 7, 5, 3],
    [2, 3, 5, 6, 5, 3, 2],
    [1, 2, 3, 4, 3, 2, 1],
]


def _score_window(window, p):
    """
    Score a single 4-cell window for player p.

    A "window" is any 4 consecutive cells in one direction.
    This function is the core scoring logic used by _scan_all_windows.

    Scoring rules:
      +1000 : all 4 cells are p's disc            -> winning position
      +10   : 3 p's discs + 1 empty               -> one move from winning
      +3    : 2 p's discs + 2 empty               -> building opportunity
      -80   : 3 opponent discs + 1 empty           -> must block this threat

    The -80 forces the AI to block opponent near-wins, but is smaller
    than +1000 so the AI won't block when it can win instead.

    Args:
        window (list): exactly 4 cell values (EMPTY, HUMAN, or AI)
        p (int):       the player we are scoring for
    Returns:
        int: score contribution from this window
    """
    opp = HUMAN if p == AI else AI    # the opponent of player p

    # Count how many of each type are in this window
    pc = window.count(p)      # player's discs
    ec = window.count(EMPTY)  # empty cells
    oc = window.count(opp)    # opponent's discs

    s = 0
    if   pc == 4:             s += 1000  # player wins through this window
    elif pc == 3 and ec == 1: s += 10    # player is one disc away from winning
    elif pc == 2 and ec == 2: s += 3     # player has a developing threat
    if   oc == 3 and ec == 1: s -= 80   # opponent is one disc away -- block!
    return s


def _scan_all_windows(b, p):
    """
    Scan EVERY possible 4-cell window on the board and sum their scores.
    Covers all four directions: horizontal, vertical, and both diagonals.
    Called by both heuristic functions.

    Args:
        b (list): current board
        p (int):  player to score for
    Returns:
        int: total window score for player p
    """
    s = 0

    # Horizontal windows
    for r in range(ROWS):
        for c in range(COLS - 3):
            s += _score_window(b[r][c:c + 4], p)

    # Vertical windows
    for c in range(COLS):
        col = [b[r][c] for r in range(ROWS)]  # extract column as a list
        for r in range(ROWS - 3):
            s += _score_window(col[r:r + 4], p)

    # Diagonal down-right windows
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            s += _score_window([b[r + i][c + i] for i in range(4)], p)

    # Diagonal down-left windows
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            s += _score_window([b[r - i][c + i] for i in range(4)], p)

    return s


def heuristic_basic(b):
    """
    HEURISTIC 1: Basic
    A simpler evaluation combining three factors:

    Factor A -- Completed fours (x200):
        score += 200 x (AI fours - Human fours)
        The x200 multiplier makes this the dominant term. No other
        factor can outweigh a completed four.

    Factor B -- Centre column occupation (x6):
        score += 6 x (number of AI discs in column 3)
        The centre column participates in the most possible 4-in-a-rows,
        making it the single most valuable column.

    Factor C -- Window scanning:
        Scores every 4-cell window using _score_window rules.

    Returns:
        int: positive = AI is ahead, negative = Human is ahead
    """
    # Factor A: completed fours weighted heavily to dominate everything else
    s = 200 * (count_fours(b, AI) - count_fours(b, HUMAN))

    # Factor B: reward AI discs specifically in the centre column (index 3)
    s += 6 * [b[r][COLS // 2] for r in range(ROWS)].count(AI)

    # Factor C: score all 4-cell windows across the entire board
    s += _scan_all_windows(b, AI)

    return s


def heuristic_advanced(b):
    """
    HEURISTIC 2: Advanced (generally stronger than Basic)
    Five factors combine for a more sophisticated evaluation:

    Factor A -- Completed fours (x200):
        Same as basic. Always the dominant term.

    Factor B -- Full position weight table:
        For every AI disc:    score += _POS[row][col]
        For every Human disc: score -= _POS[row][col]
        More precise than the basic centre-only bonus.
        Centre disc (weight=8) gives +/-8; corner disc (weight=1) gives +/-1.

    Factor C -- Window scanning:
        Same as basic -- all 4-cell windows in all directions.

    Factor D -- Mobility bonus (x2):
        score += 2 x (number of open columns)
        More open columns = more future options for the AI.
        Small on purpose -- just a tiebreaker, never overrides wins.

    Factor E -- Double threat bonus (x50):
        A "threat" = window with 3 AI discs + 1 empty (AI can win there).
        A "double threat" = 2 or more threats simultaneously.
        The human can only block ONE threat per turn -> AI wins the other.
        score += 50 x max(0, threats - 1)
        Bonus only activates when threats >= 2.

    Returns:
        int: positive = AI is ahead, negative = Human is ahead
    """
    # Factor A: completed fours (dominant term)
    s = 200 * (count_fours(b, AI) - count_fours(b, HUMAN))

    # Factor B: position weights -- every disc on the board contributes
    for r in range(ROWS):
        for c in range(COLS):
            if   b[r][c] == AI:    s += _POS[r][c]   # AI disc adds weight
            elif b[r][c] == HUMAN: s -= _POS[r][c]   # Human disc subtracts weight

    # Factor C: score all 4-cell windows
    s += _scan_all_windows(b, AI)

    # Factor D: mobility -- reward keeping more columns available
    s += 2 * len(valid_cols(b))

    # Factor E: double-threat bonus
    threats = 0

    # Count horizontal windows where AI is one disc from winning
    for r in range(ROWS):
        for c in range(COLS - 3):
            w = b[r][c:c + 4]
            if w.count(AI) == 3 and w.count(EMPTY) == 1:
                threats += 1

    # Count vertical windows where AI is one disc from winning
    for c in range(COLS):
        col = [b[r][c] for r in range(ROWS)]
        for r in range(ROWS - 3):
            w = col[r:r + 4]
            if w.count(AI) == 3 and w.count(EMPTY) == 1:
                threats += 1

    # Apply bonus only when there are 2+ simultaneous threats
    # (1 threat is blockable; 2+ threats cannot all be blocked in one move)
    s += 50 * max(0, threats - 1)

    return s


def cell_heuristic(b):
    """
    Compute a per-cell contribution grid for GUI display purposes.
    Shows how much each occupied disc contributes to the heuristic score
    based purely on its position weight.
    AI discs give positive values; Human discs give negative values.
    Empty cells remain 0.0.

    Returns:
        list: 6x7 grid of floats (position weight per occupied cell)
    """
    grid = [[0.0] * COLS for _ in range(ROWS)]
    for r in range(ROWS):
        for c in range(COLS):
            p = b[r][c]
            if p != EMPTY:
                # Add the position weight for AI disc, subtract for Human disc
                grid[r][c] = (_POS[r][c] if p == AI else -_POS[r][c])
    return grid


def move_heuristic_values(b, hfn, player=AI):
    """
    Compute the heuristic score that would result from each possible move.
    For every valid column c, simulates dropping a disc there and evaluates
    the resulting board with hfn. All other cells are set to None.

    This is what the HEURISTIC BOARD panel on the right side displays:
    it shows the score that would result from each possible AI move,
    making the AI's column preference visually obvious.

    Only the bottom-most empty row per column gets a value because that
    is the only row a disc can actually land in for each column.

    Args:
        b      (list):     current board
        hfn    (callable): heuristic function to evaluate with
        player (int):      which player is making the move (default AI)
    Returns:
        list: 6x7 grid where valid landing cells have a score, rest are None
    """
    grid = [[None] * COLS for _ in range(ROWS)]
    for c in valid_cols(b):
        r  = next_row(b, c)    # where the disc would land in column c
        b2 = copy_board(b)     # never modify the real board
        drop(b2, r, c, player) # simulate the drop
        grid[r][c] = hfn(b2)  # evaluate the resulting board
    return grid


# ══════════════════════════════════════════════════════════════
#  SECTION 4: TREE NODE CLASS
#  Represents one board state in the minimax search tree.
#  The entire search tree is a hierarchy of Node objects,
#  built during the AI's search and then rendered in the GUI.
# ══════════════════════════════════════════════════════════════

class Node:
    """
    A single node in the minimax search tree.

    Each node represents one board state reached by playing a specific column.
    Nodes are linked by parent-child relationships: each non-leaf node has one
    child per valid column that was explored from that state.

    Attributes:
        col      (int):        Column played to reach this state. -1 at the root.
        val      (float|None): The minimax value bubbled up from children,
                               or the heuristic value at a leaf node.
                               None if this node was pruned (never evaluated).
        level    (int):        Depth in the tree. 0 = root node.
        kind     (str):        One of "MAX", "MIN", "CHANCE", "LEAF", "PRUNED".
        children (list):       Child Node objects explored from this state.
        pruned   (bool):       True if this node was cut off by alpha-beta.
        alpha    (float|None): Alpha value passed into this node (alpha-beta only).
        beta     (float|None): Beta  value passed into this node (alpha-beta only).
    """
    def __init__(self, col, val, level, kind,
                 children=None, pruned=False, alpha=None, beta=None):
        self.col      = col
        self.val      = val
        self.level    = level
        self.kind     = kind
        self.children = children or []   # default to empty list
        self.pruned   = pruned
        self.alpha    = alpha
        self.beta     = beta

    def print_tree(self, prefix="", last=True, max_level=None):
        """
        Recursively print the entire tree to stdout in ASCII art format.
        Required by the assignment to show the full search tree each AI turn.

        Args:
            prefix    (str):      Indentation string built during recursion.
            last      (bool):     True if this is the last child of its parent
                                  (changes the connector: L-- for last, +-- for others).
            max_level (int|None): If set, stop printing deeper than this level.
        """
        # Choose the right tree connector symbol
        connector = "L-- " if last else "+-- "

        # Format the column label (root has no column played to reach it)
        col_str = f"col={self.col}" if self.col >= 0 else "root"

        # Format the value (pruned nodes have no value because they were never evaluated)
        val_str = (f"{self.val:.1f}" if isinstance(self.val, float)
                   else ("pruned" if self.val is None else str(self.val)))

        # Show alpha/beta only if they were set (alpha-beta algorithm mode)
        ab_str = ("" if self.alpha is None
                  else f"  a={self.alpha:.0f} B={self.beta:.0f}")

        # Mark pruned nodes clearly in the output
        pr_str = " PRUNED" if self.pruned else ""

        print(f"{prefix}{connector}[{self.kind}] {col_str}  val={val_str}{ab_str}{pr_str}")

        # Build the indentation prefix for child nodes
        # "    " if we are the last child, "|   " otherwise (to draw vertical lines)
        child_prefix = prefix + ("    " if last else "|   ")

        # If a depth limit is set and we have reached it, stop recursing
        if max_level is not None and self.level >= max_level:
            if self.children:
                print(f"{child_prefix}L-- ... ({len(self.children)} children not shown)")
            return

        # Recurse into each child, marking the last one with last=True
        for i, ch in enumerate(self.children):
            ch.print_tree(child_prefix, i == len(self.children) - 1, max_level)


# ══════════════════════════════════════════════════════════════
#  SECTION 5: AI SEARCH ALGORITHMS
#
#  All three algorithms share the same structure:
#    - Non-leaf node: try every valid column, recurse deeper
#    - Leaf node (depth=0 or board full): call heuristic, return score
#    - Bubble values back up: MAX picks highest, MIN picks lowest
#
#  _stats tracks how many nodes were visited per AI turn.
# ══════════════════════════════════════════════════════════════

# Global node counter reset to 0 before each AI search and
# incremented once per recursive call (= once per board state visited)
_stats = {"nodes": 0}


def minimax(b, depth, maxi, hfn, level=0):
    """
    ALGORITHM 1: Standard Minimax (no pruning)
    Explores the complete game tree to the given depth.
    Assumes both players play perfectly:
      - AI  (MAX player) always picks the move with the HIGHEST score
      - Human (MIN player) always picks the move with the LOWEST score

    Every possible future up to depth K is evaluated.
    No branches are skipped -- the tree is always complete and symmetric.
    This is the slowest algorithm but simplest to understand.

    Args:
        b     (list):     Current board state (never modified directly).
        depth (int):      Remaining search depth. 0 = leaf node.
        maxi  (bool):     True if it is AI's turn (maximising),
                          False if it is Human's turn (minimising).
        hfn   (callable): Heuristic function called at leaf nodes.
        level (int):      Current tree display level. 0 at the root.

    Returns:
        tuple: (best_column, best_value, tree_node)
            best_column (int):  The column the AI should play. None at leaves.
            best_value  (int):  The minimax value propagated from children.
            tree_node   (Node): The Node object for GUI tree rendering.
    """
    _stats["nodes"] += 1          # count every board state we visit
    vc   = valid_cols(b)          # which columns can we play in?
    kind = "MAX" if maxi else "MIN"  # label for this node in the tree

    # BASE CASE: leaf node
    # Stop recursing when we have reached the depth limit OR the board is full.
    # Call the heuristic to get a numeric score for this board state.
    if depth == 0 or not vc:
        v = hfn(b)
        return None, v, Node(-1, v, level, "LEAF")

    # RECURSIVE CASE: try every valid column
    # Default best column to the centre -- good opening move and safe fallback
    best_col = vc[len(vc) // 2]
    children = []
    # Start with the worst possible value for this player to beat
    bv = -math.inf if maxi else math.inf

    for c in vc:
        r  = next_row(b, c)                        # row where disc would land
        b2 = copy_board(b)                         # copy -- never modify the real board
        drop(b2, r, c, AI if maxi else HUMAN)      # simulate the move

        # Recurse: flip whose turn it is (not maxi), go one level deeper
        _, v, ch = minimax(b2, depth - 1, not maxi, hfn, level + 1)
        ch.col = c                                 # label the child with the column played
        children.append(ch)

        # Update best value: MAX picks higher, MIN picks lower
        if (maxi and v > bv) or (not maxi and v < bv):
            bv, best_col = v, c

    # Return the best column, its value, and this level's tree node
    return best_col, bv, Node(-1, bv, level, kind, children)


def minimax_ab(b, depth, alpha, beta, maxi, hfn, level=0):
    """
    ALGORITHM 2: Minimax with Alpha-Beta Pruning
    Produces IDENTICAL results to standard Minimax, but much faster.
    Skips ("prunes") branches that cannot possibly affect the final decision.

    Two values are tracked throughout the search:
      alpha: the best score the AI (MAX) is GUARANTEED so far
             -- MAX will never accept anything below alpha
      beta:  the best score the Human (MIN) is GUARANTEED so far
             -- MIN will never accept anything above beta

    PRUNING occurs when alpha >= beta:
      The current branch cannot influence the parent's decision.
      All remaining siblings are skipped (shown as PRUNED purple nodes in GUI).

    In the best case (optimal move ordering), Alpha-Beta visits roughly
    sqrt(N) nodes compared to standard Minimax -- orders of magnitude faster
    for K >= 5.

    Args:
        b     (list):   Current board state.
        depth (int):    Remaining search depth.
        alpha (float):  Best guaranteed score for MAX. Start at -infinity.
        beta  (float):  Best guaranteed score for MIN. Start at +infinity.
        maxi  (bool):   True = AI's turn (MAX), False = Human's turn (MIN).
        hfn   (callable): Heuristic function.
        level (int):    Tree display level.

    Returns:
        tuple: (best_column, best_value, tree_node)
    """
    _stats["nodes"] += 1
    vc   = valid_cols(b)
    kind = "MAX" if maxi else "MIN"

    # BASE CASE: leaf node
    if depth == 0 or not vc:
        v = hfn(b)
        return None, v, Node(-1, v, level, "LEAF")

    # RECURSIVE CASE
    best_col = vc[len(vc) // 2]
    children = []
    bv       = -math.inf if maxi else math.inf

    for c in vc:
        r  = next_row(b, c)
        b2 = copy_board(b)
        drop(b2, r, c, AI if maxi else HUMAN)

        # Save alpha/beta before this child can modify them
        # so we can record what was passed INTO this child for GUI display
        a_in, b_in = alpha, beta

        # Recurse with current alpha and beta bounds passed down
        _, v, ch = minimax_ab(b2, depth - 1, alpha, beta, not maxi, hfn, level + 1)
        ch.col   = c
        ch.alpha = a_in   # store the alpha/beta that were passed into this child
        ch.beta  = b_in
        children.append(ch)

        # Update best value
        if (maxi and v > bv) or (not maxi and v < bv):
            bv, best_col = v, c

        # Update the bound based on who is playing at this node
        if maxi:
            alpha = max(alpha, bv)  # AI raises its guaranteed floor
        else:
            beta = min(beta, bv)    # Human lowers its guaranteed ceiling

        # PRUNING CHECK
        # If alpha >= beta: the calling parent will never choose this branch.
        # MAX already has something >= beta so MIN won't allow this path.
        # MIN already has something <= alpha so MAX won't choose this path.
        # Break and skip all remaining siblings.
        if alpha >= beta:
            # Add remaining unvisited siblings as PRUNED nodes for the GUI tree
            child_kind = "MIN" if maxi else "MAX"
            for pc in vc[vc.index(c) + 1:]:
                children.append(Node(pc, None, level + 1, child_kind, pruned=True))
            break   # stop exploring -- prune the rest

    return best_col, bv, Node(-1, bv, level, kind, children, alpha=alpha, beta=beta)


def _outcomes(col, vc):
    """
    Compute the probability distribution for Expected Minimax disc placement.

    When a player intends to drop in column col, the disc may land in a
    neighbouring column due to randomness. Distribution:
      60% -> lands in the intended column col
      20% -> lands in col - 1 (left neighbour)
      20% -> lands in col + 1 (right neighbour)

    If a neighbour column is not valid (out of range or full), its 20%
    is redirected back to the intended column instead.
    The returned dict always sums to exactly 1.0.

    Args:
        col (int):  The column the player intends to play.
        vc  (list): List of currently valid (playable) columns.
    Returns:
        dict: {actual_column: probability} -- always sums to 1.0
    """
    probs = {col: 0.6}   # 60% chance of landing exactly where intended
    for nc in (col - 1, col + 1):   # check left and right neighbours
        if nc in vc:
            # Neighbour is a valid column -- add its 20% probability
            probs[nc] = probs.get(nc, 0) + 0.2
        else:
            # Neighbour is invalid -- redirect that 20% to intended column
            probs[col] += 0.2
    return probs


def exp_minimax(b, depth, maxi, hfn, level=0):
    """
    ALGORITHM 3: Expected Minimax
    Extends standard Minimax with stochastic (random) disc placement.

    In standard Minimax, column C always produces outcome C.
    In Expected Minimax, choosing column C produces:
      column C   with probability 0.60
      column C-1 with probability 0.20
      column C+1 with probability 0.20

    Between every MAX/MIN decision node and its children, a CHANCE node
    is inserted. The CHANCE node computes the EXPECTED VALUE (weighted average):
        expected = 0.60 x value(col C)
                 + 0.20 x value(col C-1)
                 + 0.20 x value(col C+1)

    The MAX/MIN nodes then choose between these expected values.
    This models uncertainty where the AI cannot guarantee exact placement.

    Tree structure comparison:
        Standard:  MAX -> MIN -> LEAF
        Expected:  MAX -> CHANCE -> MIN -> CHANCE -> LEAF

    Args:
        b     (list):     Current board state.
        depth (int):      Remaining search depth.
        maxi  (bool):     True = AI's turn (MAX), False = Human's turn (MIN).
        hfn   (callable): Heuristic function.
        level (int):      Tree display level.

    Returns:
        tuple: (best_column, best_value, tree_node)
    """
    _stats["nodes"] += 1
    vc   = valid_cols(b)
    kind = "MAX" if maxi else "MIN"

    # BASE CASE: leaf node
    if depth == 0 or not vc:
        v = hfn(b)
        return None, v, Node(-1, v, level, "LEAF")

    # RECURSIVE CASE
    best_col = vc[len(vc) // 2]
    children = []
    bv       = -math.inf if maxi else math.inf

    for c in vc:
        # Get the probability distribution for this intended column
        outs = _outcomes(c, vc)
        exp  = 0.0   # accumulates the probability-weighted expected value
        cc   = []    # children of the CHANCE node for this column

        # Filter out any outcome column that is completely full
        # (next_row returns -1 for full columns -- those outcomes are impossible)
        outcomes_used = [(ac, prob, next_row(b, ac))
                         for ac, prob in outs.items() if next_row(b, ac) != -1]

        # Renormalise probabilities so they still sum to 1.0 after filtering
        total_prob = sum(prob for _, prob, _ in outcomes_used)

        for ac, prob, r in outcomes_used:
            # Normalise this outcome's probability
            norm_prob = prob / total_prob if total_prob > 0 else 0

            b2 = copy_board(b)
            drop(b2, r, ac, AI if maxi else HUMAN)  # disc lands in actual column ac

            # Recurse -- level+2 because we insert a CHANCE node between levels
            _, v, ch = exp_minimax(b2, depth - 1, not maxi, hfn, level + 2)
            ch.col = ac
            cc.append(ch)

            # Add the probability-weighted contribution of this outcome
            exp += norm_prob * v

        # Create the CHANCE node with the expected value and its outcome children
        chance = Node(c, exp, level + 1, "CHANCE", cc)
        children.append(chance)

        # MAX picks the column with the highest expected value
        # MIN picks the column with the lowest expected value
        if (maxi and exp > bv) or (not maxi and exp < bv):
            bv, best_col = exp, c

    return best_col, bv, Node(-1, bv, level, kind, children)


def run_ai(board, alg, k, hfn):
    """
    Entry point called by the GUI to trigger the AI's turn.
    Resets the node counter, starts the timer, dispatches to the
    correct algorithm, and returns everything needed for display and logging.

    Args:
        board (list):     Current board state.
        alg   (str):      Algorithm to use: "minimax", "alphabeta", or "expected".
        k     (int):      Search depth (how many moves ahead to look).
        hfn   (callable): Heuristic function to evaluate leaf nodes.

    Returns:
        tuple: (best_col, nodes_expanded, elapsed_ms, tree_root)
            best_col       (int):   Column the AI decided to play.
            nodes_expanded (int):   Total board states evaluated this turn.
            elapsed_ms     (float): Wall-clock time the search took in milliseconds.
            tree_root      (Node):  Root of the full search tree for GUI display.
    """
    _stats["nodes"] = 0   # reset counter -- fresh count for this turn
    t0 = time.time()      # start the clock

    if alg == "minimax":
        # Standard Minimax: complete tree, no pruning
        col, _, root = minimax(board, k, True, hfn)
    elif alg == "alphabeta":
        # Alpha-Beta: same result as Minimax but much fewer nodes explored
        col, _, root = minimax_ab(board, k, -math.inf, math.inf, True, hfn)
    else:
        # Expected Minimax: stochastic placement with CHANCE nodes
        col, _, root = exp_minimax(board, k, True, hfn)

    elapsed_ms = (time.time() - t0) * 1000   # convert seconds to milliseconds
    return col, _stats["nodes"], elapsed_ms, root


# ══════════════════════════════════════════════════════════════
#  SECTION 6: CONSOLE OUTPUT (required by assignment)
#  These functions print readable information to the terminal
#  after every move, showing the board, the search tree,
#  and the heuristic evidence for the AI's decision.
# ══════════════════════════════════════════════════════════════

def console_board(b):
    """
    Print the current board state to stdout.
    H = Human disc, A = AI disc, . = empty cell.
    Called after every human move and every AI move.
    """
    print("\n  Board (H=Human  A=AI  .=empty)")
    print("  " + "  ".join(str(c) for c in range(COLS)))
    for r in range(ROWS):
        print("  " + "  ".join(
            "." if b[r][c] == EMPTY else ("H" if b[r][c] == HUMAN else "A")
            for c in range(COLS)
        ))
    print()


def console_tree(root, k):
    """
    Print the full minimax search tree to stdout in ASCII art form.
    Calls Node.print_tree() which recursively formats every node.
    Required by the assignment to show the full search tree each AI move.

    Args:
        root (Node): Root node of the search tree built this turn.
        k    (int):  Search depth used (shown in the header).
    """
    print("\n" + "=" * 60)
    print(f"  FULL MINIMAX TREE  (K={k})")
    print("=" * 60)
    if root:
        root.print_tree(last=True, max_level=None)
    print("=" * 60 + "\n")


def console_heuristic(b, hfn):
    """
    Print detailed heuristic evidence to stdout.
    Required by the assignment to show how the heuristic was applied.
    Prints three sections:
      1. Total heuristic score and completed fours count
      2. Per-cell position-weight contribution grid
      3. Heuristic value for every possible AI move (the heuristic board)

    Args:
        b   (list):     Current board state.
        hfn (callable): Heuristic function to evaluate with.
    """
    print("  Current board heuristic details:")
    print(f"  Total heuristic score: {hfn(b)}")
    print(f"  Completed fours: AI={count_fours(b, AI)}  Human={count_fours(b, HUMAN)}")

    # Section 2: per-cell positional weight contribution
    print("\n  Occupied-cell contribution grid (position weights):")
    print("  " + " ".join(f"C{c:>5}" for c in range(COLS)))
    g = cell_heuristic(b)
    for r in range(ROWS):
        print("  " + "".join(f"{g[r][c]:+6.0f}" for c in range(COLS)))

    # Section 3: heuristic score for every possible AI move
    print("\n  AI move heuristic values if AI drops in each valid column:")
    print("  " + " ".join(f"C{c:>7}" for c in range(COLS)))
    mv = move_heuristic_values(b, hfn, AI)
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            row.append("   .   " if mv[r][c] is None else f"{mv[r][c]:+7.0f}")
        print("  " + "".join(row))
    print()


def append_experiment_result(alg, hname, k, nodes, ms, col, board, hfn):
    """
    Append one row to the experiment CSV file after each AI move.
    Used for the report comparison table between algorithms and heuristics.
    Creates the file with a header row if it does not yet exist.

    CSV columns:
        algorithm              -- minimax / alphabeta / expected
        heuristic              -- basic / advanced
        K                      -- search depth used
        time_ms                -- how long the AI took to decide (milliseconds)
        nodes_expanded         -- board states evaluated this turn
        chosen_column          -- which column the AI played
        human_fours            -- Human's completed fours at this moment
        ai_fours               -- AI's completed fours at this moment
        total_heuristic_after_move -- heuristic score after the AI placed its disc

    Args:
        alg   (str):     Algorithm name string.
        hname (str):     Heuristic name string.
        k     (int):     Search depth.
        nodes (int):     Nodes expanded this turn.
        ms    (float):   Time taken in milliseconds.
        col   (int):     Column the AI played.
        board (list):    Board state AFTER the AI placed its disc.
        hfn   (callable): Heuristic function.
    """
    fn = "connect4_results.csv"
    write_header = not os.path.exists(fn)   # write header only for a new file
    with open(fn, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["algorithm", "heuristic", "K", "time_ms", "nodes_expanded",
                        "chosen_column", "human_fours", "ai_fours",
                        "total_heuristic_after_move"])
        w.writerow([alg, hname, k, f"{ms:.3f}", nodes, col,
                    count_fours(board, HUMAN), count_fours(board, AI), hfn(board)])


# ══════════════════════════════════════════════════════════════
#  SECTION 7: LIVE TREE CANVAS (GUI -- BONUS)
#  Renders the minimax search tree graphically after each AI turn.
#  The tree is scrollable in both directions because at high K
#  values it can be thousands of nodes wide.
# ══════════════════════════════════════════════════════════════

class TreeCanvas(tk.Frame):
    """
    A scrollable tkinter canvas that draws the minimax search tree
    as a graph of colour-coded rectangular nodes connected by edges.

    Layout algorithm:
      1. Leaf nodes are placed left-to-right in order of discovery.
      2. Each parent node is centred over its leftmost and rightmost child.
      3. Depth (level in the tree) determines the vertical position.

    Node appearance:
      - Background colour by kind: MAX=blue, MIN=red, CHANCE=amber,
        LEAF=green, PRUNED=purple
      - Each node shows: column played, minimax value, and optionally alpha/beta
      - Pruned branches use dashed edges to distinguish them

    Class-level constants:
      NW   (int): Node width in pixels
      NH   (int): Node height in pixels
      HGAP (int): Horizontal gap between sibling nodes
      VGAP (int): Vertical gap between tree levels
    """
    NW   = 78    # node width in pixels
    NH   = 38    # node height in pixels
    HGAP = 12    # horizontal gap between sibling nodes
    VGAP = 56    # vertical gap between tree levels

    def __init__(self, parent):
        super().__init__(parent, bg=CP)
        self._build()

    def _build(self):
        """Build the header bar, colour legend, and scrollable canvas."""

        # Header bar with title on the left and live stats on the right
        hdr = tk.Frame(self, bg=CDARK, pady=4)
        hdr.pack(fill="x")
        tk.Label(hdr, text="MINIMAX TREE", font=("Courier", 11, "bold"),
                 bg=CDARK, fg=CW).pack(side="left", padx=8)
        # This label is updated after every AI turn with algorithm/K/nodes/time
        self._info_lbl = tk.Label(hdr, text="", font=("Courier", 9),
                                  bg=CDARK, fg=CG)
        self._info_lbl.pack(side="right", padx=8)

        # Colour legend: shows what each node background colour means
        leg = tk.Frame(self, bg=CP, pady=3)
        leg.pack(fill="x")
        for kind, (bg, fg) in NODE_COLORS.items():
            f = tk.Frame(leg, bg=bg, padx=5, pady=1)
            f.pack(side="left", padx=3)
            tk.Label(f, text=kind, font=("Courier", 8, "bold"), bg=bg, fg=fg).pack()

        # Scrollable canvas area
        wrap = tk.Frame(self, bg=CP)
        wrap.pack(fill="both", expand=True)
        self.cv = tk.Canvas(wrap, bg="#0a0a14", highlightthickness=0)

        # Vertical and horizontal scrollbars linked to the canvas
        sy = tk.Scrollbar(wrap, orient="vertical",   command=self.cv.yview)
        sx = tk.Scrollbar(wrap, orient="horizontal", command=self.cv.xview)
        self.cv.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right",  fill="y")
        sx.pack(side="bottom", fill="x")
        self.cv.pack(fill="both", expand=True)

        # Mouse wheel scrolling -- cross-platform bindings
        self.cv.bind("<MouseWheel>",
                     lambda e: self.cv.yview_scroll(int(-1 * (e.delta / 120)), "units"))
        self.cv.bind("<Button-4>",
                     lambda e: self.cv.yview_scroll(-1, "units"))   # Linux scroll up
        self.cv.bind("<Button-5>",
                     lambda e: self.cv.yview_scroll(1,  "units"))   # Linux scroll down
        self.cv.bind("<Shift-MouseWheel>",
                     lambda e: self.cv.xview_scroll(int(-1 * (e.delta / 120)), "units"))

        self._placeholder()   # show waiting message until the first AI turn

    def _placeholder(self):
        """Show a 'Waiting for AI move' message on the empty canvas."""
        self.cv.delete("all")
        self.cv.create_text(TREE_W // 2 - 20, 120,
                            text="Waiting for AI move...", fill=CG, font=("Courier", 13))

    def update_tree(self, root, k, alg, nodes, ms):
        """
        Recompute the full layout and redraw the entire tree on the canvas.
        Called by the App after every AI turn with the new search tree.

        Steps:
          1. Update the header info label
          2. Clear the canvas
          3. Assign (x, y) pixel positions to every node
          4. Configure the scroll region to fit the full tree
          5. Draw all edges (lines between nodes)
          6. Draw all nodes (coloured rectangles with text)
          7. Reset scroll to top-left

        Args:
            root  (Node):  Root of the new search tree.
            k     (int):   Search depth used.
            alg   (str):   Algorithm name (for the header label).
            nodes (int):   Nodes expanded (for the header label).
            ms    (float): Time taken in milliseconds (for the header label).
        """
        self._info_lbl.config(text=f"alg={alg}  K={k}  nodes={nodes}  {ms:.0f}ms")
        self.cv.delete("all")   # wipe the canvas completely

        if root is None:
            self._placeholder()
            return

        # Layout pass: compute (x, y) pixel position for every node
        self._pos      = {}   # maps id(node) -> (x, y) pixel centre position
        self._x_cursor = [0]  # mutable counter tracking next leaf x slot
        self._assign_layout(root, 0)

        # Set scroll region to encompass the entire tree with a small margin
        max_x = max(x for x, _ in self._pos.values()) + self.NW + 20
        max_y = max(y for _, y in self._pos.values()) + self.NH + 20
        self.cv.configure(scrollregion=(0, 0, max_x, max_y))

        # Draw edges first (so they appear behind the node rectangles)
        self._draw_edges(root)
        # Draw nodes on top of edges
        self._draw_nodes(root)

        # Reset scroll to top-left corner after every redraw
        self.cv.xview_moveto(0)
        self.cv.yview_moveto(0)

    def _assign_layout(self, node, depth):
        """
        Recursively assign a pixel (x, y) centre position to every node.

        Layout rules:
          - Leaf nodes: assigned x positions sequentially left-to-right.
          - Interior nodes: centred between their leftmost and rightmost child.
          - Y position = depth * (NH + VGAP) + top margin.

        Args:
            node  (Node): The node to assign a position to.
            depth (int):  Current recursion depth (0 = root).
        """
        if not node.children:
            # Leaf node: take the next available horizontal slot
            x = self._x_cursor[0] * (self.NW + self.HGAP) + self.NW // 2 + 10
            self._x_cursor[0] += 1
        else:
            # Interior node: recurse into all children first, then centre
            xs = []
            for ch in node.children:
                self._assign_layout(ch, depth + 1)
                xs.append(self._pos[id(ch)][0])
            # Centre this node horizontally over its leftmost and rightmost child
            x = (xs[0] + xs[-1]) / 2

        # Y position is fixed by depth (each level is one step further down)
        y = depth * (self.NH + self.VGAP) + 20
        self._pos[id(node)] = (x, y)

    def _draw_edges(self, node):
        """
        Recursively draw a line from each node to each of its children.
        Pruned branches use a dashed line style to distinguish them visually.

        Args:
            node (Node): The parent node whose edges to draw.
        """
        nx, ny = self._pos[id(node)]
        for ch in node.children:
            cx, cy = self._pos[id(ch)]
            dash   = (4, 4) if ch.pruned else ()   # dashed line for pruned branches
            self.cv.create_line(nx, ny + self.NH, cx, cy,
                                fill="#2d3748", width=1.5, dash=dash)
            self._draw_edges(ch)   # recurse into grandchildren

    def _draw_nodes(self, node):
        """
        Recursively draw each node as a colour-coded rectangle with text.
        Three text lines are drawn inside each rectangle:
          Line 1 (top):    "col=N" or "root" -- which column was played
          Line 2 (middle): minimax value (or "pruned" if never evaluated)
          Line 3 (bottom): alpha/beta values (alpha-beta mode only)

        Args:
            node (Node): The node to draw.
        """
        nx, ny = self._pos[id(node)]

        # Pruned nodes override their kind to show the PRUNED colour scheme
        kind   = "PRUNED" if node.pruned else node.kind
        bg, fg = NODE_COLORS.get(kind, ("#222", "#fff"))

        # Draw the rectangle background for the node
        x0, y0 = nx - self.NW // 2, ny
        x1, y1 = nx + self.NW // 2, ny + self.NH
        self.cv.create_rectangle(x0, y0, x1, y1, fill=bg, outline=fg, width=1)

        # Line 1: column label (bold, in foreground colour)
        col_s = f"col={node.col}" if node.col >= 0 else "root"
        self.cv.create_text(nx, ny + 10, text=col_s, fill=fg, font=("Courier", 7, "bold"))

        # Line 2: minimax value (white text so it is readable on all backgrounds)
        val_s = ("pruned" if node.val is None
                 else (f"{node.val:.1f}" if isinstance(node.val, float) else str(node.val)))
        self.cv.create_text(nx, ny + 24, text=val_s, fill=CW, font=("Courier", 8))

        # Line 3: alpha/beta display (only in alpha-beta mode, only on non-pruned nodes)
        if node.alpha is not None and not node.pruned:
            ab = f"a{node.alpha:.0f}/B{node.beta:.0f}"
            self.cv.create_text(nx, ny + 34, text=ab, fill="#94a3b8", font=("Courier", 6))

        # Recurse into all child nodes
        for ch in node.children:
            self._draw_nodes(ch)


# ══════════════════════════════════════════════════════════════
#  SECTION 8: HEURISTIC BOARD PANEL
#  Displays a 6x7 grid showing the heuristic value that would
#  result from each possible AI move this turn.
#  Required by the assignment: show heuristic values on the board.
# ══════════════════════════════════════════════════════════════

class HeuristicPanel(tk.Frame):
    """
    Right-side panel that displays per-cell heuristic information.

    Cell display logic:
      "A"          -- AI disc is here (red text, dark green background)
      "H"          -- Human disc is here (yellow text, dark red background)
      green number -- heuristic score if AI drops here (positive = good for AI)
      red number   -- heuristic score if AI drops here (negative = bad for AI)
      "."          -- cell is empty but unreachable this turn

    Only ONE cell per column shows a number -- the lowest empty row in
    that column, because that is the only position a disc can actually land.

    Below the grid:
      - Total heuristic score for the current board state
      - Count of completed fours for AI and Human separately
    """
    def __init__(self, parent):
        super().__init__(parent, bg=CP)
        self._build()

    def _build(self):
        """Build all the label widgets for the grid and the summary row."""

        # Title bar
        tk.Label(self, text="HEURISTIC BOARD", font=("Courier", 10, "bold"),
                 bg=CDARK, fg=CW, pady=4).pack(fill="x")
        tk.Label(self, text="valid AI move values; discs marked A/H",
                 font=("Courier", 8), bg=CP, fg=CG).pack()

        # 6x7 grid of cell labels
        gf = tk.Frame(self, bg=CP, pady=6)
        gf.pack()

        # Column header row: blank spacer + "C0" through "C6"
        tk.Label(gf, text=" ", width=2, bg=CP).grid(row=0, column=0)
        for c in range(COLS):
            tk.Label(gf, text=f"C{c}", font=("Courier", 9, "bold"),
                     bg=CP, fg=CG, width=5).grid(row=0, column=c + 1)

        # Build and store all 42 cell labels in self._cells[row][col]
        self._cells = []
        for r in range(ROWS):
            row_cells = []
            # Row number label on the left edge of each row
            tk.Label(gf, text=str(r), font=("Courier", 9),
                     bg=CP, fg=CG, width=2).grid(row=r + 1, column=0)
            for c in range(COLS):
                lbl = tk.Label(gf, text=".", font=("Courier", 10, "bold"),
                               bg="#0d0d1e", fg=CG, width=5, relief="flat", pady=4)
                lbl.grid(row=r + 1, column=c + 1, padx=1, pady=1)
                row_cells.append(lbl)
            self._cells.append(row_cells)

        # Thin horizontal divider line between grid and summary
        tk.Frame(self, bg=CG, height=1).pack(fill="x", padx=8, pady=4)

        # Total heuristic score label
        tot_f = tk.Frame(self, bg=CP)
        tot_f.pack(fill="x", padx=8)
        tk.Label(tot_f, text="Total heuristic:", font=("Courier", 10),
                 bg=CP, fg=CG).pack(side="left")
        self._total = tk.Label(tot_f, text="--", font=("Courier", 11, "bold"),
                               bg=CP, fg=CGR)
        self._total.pack(side="right")

        # Completed fours count for each player
        pf = tk.Frame(self, bg=CP)
        pf.pack(fill="x", padx=8, pady=2)
        tk.Label(pf, text="AI fours:", font=("Courier", 9), bg=CP, fg=CG).pack(side="left")
        self._ai4 = tk.Label(pf, text="0", font=("Courier", 10, "bold"), bg=CP, fg=CR)
        self._ai4.pack(side="left", padx=4)
        tk.Label(pf, text="  Human fours:", font=("Courier", 9), bg=CP, fg=CG).pack(side="left")
        self._hu4 = tk.Label(pf, text="0", font=("Courier", 10, "bold"), bg=CP, fg=CY)
        self._hu4.pack(side="left", padx=4)

    def update(self, board, hfn):
        """
        Refresh every cell label and the summary row to match the current board.
        Called after every move (human or AI) to keep the display current.

        Decision logic for each cell:
          - Contains AI disc:         show "A", dark green bg, red text
          - Contains Human disc:      show "H", dark red bg, yellow text
          - Valid AI landing cell:    show heuristic score (green=positive, red=negative)
          - Other empty cell:         show "." (cannot be landed in this turn)

        Args:
            board (list):     The current board state to display.
            hfn   (callable): Heuristic function for computing move values.
        """
        # Compute heuristic score for every possible AI move this turn
        moves = move_heuristic_values(board, hfn, AI)
        # Compute the overall heuristic score of the current board
        total = hfn(board)

        for r in range(ROWS):
            for c in range(COLS):
                p = board[r][c]
                if p == AI:
                    txt, bg, fg = "A", "#1a3a1a", CR         # AI disc already here
                elif p == HUMAN:
                    txt, bg, fg = "H", "#3a1a1a", CY         # Human disc already here
                elif moves[r][c] is not None:
                    # This is a valid AI landing cell -- show the move's heuristic value
                    txt = str(int(moves[r][c]))
                    bg  = "#102a43"
                    fg  = CGR if moves[r][c] >= 0 else CR    # green=good, red=bad for AI
                else:
                    txt, bg, fg = ".", "#0d0d1e", CG         # unreachable this turn

                self._cells[r][c].config(text=txt, bg=bg, fg=fg)

        # Update the summary labels below the grid
        self._total.config(text=str(total), fg=CGR if total >= 0 else CR)
        self._ai4.config(text=str(count_fours(board, AI)))
        self._hu4.config(text=str(count_fours(board, HUMAN)))


# ══════════════════════════════════════════════════════════════
#  SECTION 9: MAIN APPLICATION CLASS
#  Manages the overall game flow:
#    Menu -> configure settings -> start game -> human turn
#    -> AI turn -> check game over -> repeat or return to menu
# ══════════════════════════════════════════════════════════════

class App:
    """
    Top-level application class.
    Controls the game flow from the menu screen through gameplay.
    Owns the board state, tracks whose turn it is, and coordinates
    all three UI panels: game board, tree canvas, and heuristic panel.
    """

    def __init__(self, root):
        """
        Initialise the application window and show the menu screen immediately.

        Args:
            root (tk.Tk): The root tkinter window created at the entry point.
        """
        self.root = root
        self.root.title("Connect 4 AI -- CCE Assignment 2")
        self.root.resizable(True, True)
        self.root.configure(bg=CB)
        self._menu()   # show the settings menu on startup

    # ── MENU SCREEN ───────────────────────────────────────────

    def _menu(self):
        """
        Build and display the settings menu screen.
        The player selects:
          - Algorithm: Minimax / Alpha-Beta / Expected Minimax
          - Heuristic: Basic / Advanced
          - Depth K: 1 through 8 via a slider
        Then clicks "START GAME" to begin.
        """
        self._clear()                       # remove any existing widgets first
        self.root.geometry("520x560")       # menu window is narrower than game window

        f = tk.Frame(self.root, bg=CB, padx=44, pady=28)
        f.pack(fill="both", expand=True)

        # Game title and subtitle
        tk.Label(f, text="CONNECT  4", font=("Courier", 30, "bold"),
                 bg=CB, fg=CY).pack()
        tk.Label(f, text="AI Agent -- Assignment 2\nAlexandria National University - CCE",
                 font=("Courier", 11), bg=CB, fg=CG).pack(pady=(2, 18))

        # Helper function to create bold section heading labels
        def section(t):
            tk.Label(f, text=t, font=("Courier", 12, "bold"),
                     bg=CB, fg=CW).pack(anchor="w", pady=(10, 2))

        # Algorithm selection: three radio buttons
        section("Algorithm")
        self._alg = tk.StringVar(value="alphabeta")   # default: alpha-beta (recommended)
        for v, lbl in [
            ("minimax",   "1 - Minimax  (no pruning)"),
            ("alphabeta", "2 - Minimax + Alpha-Beta  *"),
            ("expected",  "3 - Expected Minimax  (P=0.6 / 0.2 / 0.2)"),
        ]:
            tk.Radiobutton(f, text=lbl, variable=self._alg, value=v,
                           font=("Courier", 11), bg=CB, fg=CW, selectcolor=CP,
                           activebackground=CB, activeforeground=CGR).pack(anchor="w", pady=1)

        # Heuristic selection: two radio buttons
        section("Heuristic")
        self._heu = tk.StringVar(value="advanced")   # default: advanced (recommended)
        for v, lbl in [
            ("basic",    "1 - Basic   (fours + windows + centre)"),
            ("advanced", "2 - Advanced  (+ position table + threats)  *"),
        ]:
            tk.Radiobutton(f, text=lbl, variable=self._heu, value=v,
                           font=("Courier", 11), bg=CB, fg=CW, selectcolor=CP,
                           activebackground=CB, activeforeground=CGR).pack(anchor="w", pady=1)

        # Depth K: slider from 1 to 8 with a live numeric display
        section("Depth  K")
        kf = tk.Frame(f, bg=CB)
        kf.pack(anchor="w")
        self._k = tk.IntVar(value=4)   # default depth: 4
        tk.Scale(kf, from_=1, to=8, orient="horizontal", variable=self._k,
                 length=220, bg=CB, fg=CW, highlightthickness=0,
                 troughcolor=CP, activebackground=CGR,
                 font=("Courier", 9)).pack(side="left")
        # Large label that updates live as the slider moves
        tk.Label(kf, textvariable=self._k, font=("Courier", 15, "bold"),
                 bg=CB, fg=CGR, width=3).pack(side="left")

        # Colour reminder and the Start button
        tk.Label(f, text="\nYou = Yellow  -  AI = Red",
                 font=("Courier", 10), bg=CB, fg=CG).pack()
        tk.Button(f, text=">>  START GAME", font=("Courier", 15, "bold"),
                  bg=CR, fg=CW, activebackground="#b91c1c", bd=0,
                  padx=22, pady=10, command=self._start).pack(pady=16)

    # ── GAME START ────────────────────────────────────────────

    def _start(self):
        """
        Read the menu selections, initialise all game state variables,
        build the game UI, and draw the initial empty board.
        Called when the player clicks the "START GAME" button.
        """
        # Read the three settings from menu widgets
        self.alg      = self._alg.get()
        self.k        = self._k.get()
        heu           = self._heu.get()

        # Store heuristic function reference and its display name
        self.hfn      = heuristic_advanced if heu == "advanced" else heuristic_basic
        self.hfn_name = heu

        # Initialise game state
        self.board    = make_board()     # fresh 6x7 board, all cells EMPTY
        self.turn     = HUMAN            # human always moves first
        self.over     = False            # flag: True when the game has ended
        self.h_score  = 0               # human's completed 4-in-a-rows count
        self.ai_score = 0               # AI's completed 4-in-a-rows count
        self.hover    = COLS // 2       # hover disc column (starts above centre)

        # Print game session header to the terminal
        print(f"\n{'='*60}\n  Connect 4  |  alg={self.alg}  |  K={self.k}"
              f"  |  heuristic={self.hfn_name}\n{'='*60}\n")

        # Switch the window from the menu layout to the game layout
        self._clear()
        self.root.geometry(f"{WIN_W}x{WIN_H}")
        self._build_ui()
        self._redraw_board()

    # ── BUILD GAME UI ─────────────────────────────────────────

    def _build_ui(self):
        """
        Construct all three panels of the game UI and the top header bar.

        Layout (left to right):
          Left panel   -- game board canvas (BW wide)
          Middle panel -- TreeCanvas with scrollable minimax tree (TREE_W wide)
          Right panel  -- HeuristicPanel + last-move stats (INFO_W wide)
        """
        self.root.configure(bg=CB)

        # Top header bar: shows current settings and the back-to-menu button
        top = tk.Frame(self.root, bg=CDARK, pady=5)
        top.pack(fill="x")
        tk.Label(top, text=f"  alg: {self.alg}  |  K={self.k}  |  heuristic: {self.hfn_name}",
                 font=("Courier", 10), bg=CDARK, fg=CG).pack(side="left")
        tk.Button(top, text="<< Menu", font=("Courier", 10), bg=CB, fg=CW,
                  bd=0, padx=8, command=self._menu).pack(side="right", padx=8)

        # Main content frame containing the three side-by-side panels
        main = tk.Frame(self.root, bg=CB)
        main.pack(fill="both", expand=True)

        # LEFT PANEL: game board canvas
        left = tk.Frame(main, bg=CB)
        left.pack(side="left", fill="y")

        # Canvas where all board drawing happens
        self.cv = tk.Canvas(left, width=BW, height=BH, bg=CB, highlightthickness=0)
        self.cv.pack()
        # Bind mouse events: move updates hover disc, click plays a move
        self.cv.bind("<Motion>",   self._hover_ev)
        self.cv.bind("<Button-1>", self._click_ev)

        # Score bar directly below the board canvas
        sb = tk.Frame(left, bg=CDARK, pady=4)
        sb.pack(fill="x")
        self._lh  = tk.Label(sb, text="Human: 0", font=("Courier", 11, "bold"),
                              bg=CDARK, fg=CY)
        self._lh.pack(side="left", padx=12)
        self._la  = tk.Label(sb, text="AI: 0", font=("Courier", 11, "bold"),
                              bg=CDARK, fg=CR)
        self._la.pack(side="left", padx=12)
        # Status message label (changes to show whose turn, AI thinking, result)
        self._lst = tk.Label(sb, text="Your turn! Click a column.",
                             font=("Courier", 10), bg=CDARK, fg=CW)
        self._lst.pack(side="right", padx=12)

        # MIDDLE PANEL: live scrollable minimax tree (bonus feature)
        self.tree_cv = TreeCanvas(main)
        self.tree_cv.pack(side="left", fill="both", expand=True)

        # RIGHT PANEL: heuristic board grid + last-move performance stats
        right = tk.Frame(main, bg=CP, width=INFO_W)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)   # prevent child widgets from resizing the frame

        # Heuristic board panel (the 6x7 grid)
        self.hpanel = HeuristicPanel(right)
        self.hpanel.pack(fill="x", padx=6, pady=8)

        # Last AI move statistics section
        tk.Frame(right, bg=CG, height=1).pack(fill="x", padx=8, pady=6)  # divider line
        tk.Label(right, text="Last AI move", font=("Courier", 10, "bold"),
                 bg=CP, fg=CW).pack(anchor="w", padx=8)
        self._lnodes = tk.Label(right, text="nodes:  --", font=("Courier", 9), bg=CP, fg=CG)
        self._lnodes.pack(anchor="w", padx=12)
        self._ltime  = tk.Label(right, text="time:   --", font=("Courier", 9), bg=CP, fg=CG)
        self._ltime.pack(anchor="w", padx=12)
        self._lcol   = tk.Label(right, text="column: --", font=("Courier", 9), bg=CP, fg=CG)
        self._lcol.pack(anchor="w", padx=12)

    # ── BOARD DRAWING ─────────────────────────────────────────

    def _redraw_board(self):
        """
        Completely redraw the game board canvas from scratch.
        Called after every event that changes the board appearance or hover state.

        Drawing order (bottom to top):
          1. Clear the entire canvas
          2. Draw the hover area (top row, above the grid)
          3. Draw all 42 board cells as blue rectangles
          4. Draw each disc as a coloured circle inside its cell
          5. Update the score labels below the board
        """
        cv = self.cv
        cv.delete("all")   # clear all previously drawn items

        # Hover area: the row above the board where the ghost disc floats
        cv.create_rectangle(0, 0, BW, CELL, fill=CB, outline="")
        if not self.over and self.turn == HUMAN:
            # Draw the yellow hover disc centred above the current hover column
            hx = self.hover * CELL + CELL // 2
            cv.create_oval(hx - RAD, CELL // 2 - RAD,
                           hx + RAD, CELL // 2 + RAD, fill=CY, outline="")

        # Draw all board cells and their discs
        for r in range(ROWS):
            for c in range(COLS):
                # Pixel coordinates of the top-left corner of this cell
                # +1 row offset because row 0 is the hover area above the grid
                bx, by = c * CELL, (r + 1) * CELL

                # Draw the blue cell background rectangle
                cv.create_rectangle(bx, by, bx + CELL, by + CELL,
                                    fill=CBLU, outline=CB, width=2)

                # Choose disc fill colour based on what is in this cell
                p   = self.board[r][c]
                col = CE if p == EMPTY else (CY if p == HUMAN else CR)

                # Draw the disc as a circle centred in the cell
                cx, cy = bx + CELL // 2, by + CELL // 2
                cv.create_oval(cx - RAD, cy - RAD, cx + RAD, cy + RAD,
                               fill=col, outline="")

        # Update the score labels in the bar below the board
        self._lh.config(text=f"Human: {self.h_score} fours")
        self._la.config(text=f"AI: {self.ai_score} fours")

    def _status(self, msg, fg=CW):
        """
        Update the status message label in the score bar.

        Args:
            msg (str): The message to display.
            fg  (str): Text colour hex string (default white).
        """
        self._lst.config(text=msg, fg=fg)

    # ── EVENT HANDLERS ────────────────────────────────────────

    def _hover_ev(self, e):
        """
        Handle mouse movement over the board canvas.
        Updates the hover column index and redraws only when the column changes
        (avoids unnecessary redraws when the mouse stays within the same column).

        Args:
            e: tkinter mouse motion event. e.x is the x pixel coordinate.
        """
        if self.over or self.turn != HUMAN:
            return   # ignore hover when game over or it is AI's turn
        # Convert pixel x position to column index, clamped to valid range
        c = min(e.x // CELL, COLS - 1)
        if c != self.hover:
            self.hover = c
            self._redraw_board()

    def _click_ev(self, e):
        """
        Handle a mouse click on the board canvas.
        Converts the click x coordinate to a column index and plays there.

        Args:
            e: tkinter mouse click event. e.x is the x pixel coordinate.
        """
        if self.over or self.turn != HUMAN:
            return   # ignore clicks when game is over or it is AI's turn
        c = e.x // CELL   # convert pixel x to column index
        if c >= COLS or not valid(self.board, c):
            return   # ignore clicks outside the board or on a full column
        self._human_play(c)

    def _human_play(self, c):
        """
        Execute the human player's move in column c.

        Steps performed:
          1. Simulate gravity to find the landing row (next_row)
          2. Place the disc on the board
          3. Recount completed fours for both players
          4. Print the board state to the terminal
          5. Redraw the board canvas and update the heuristic panel
          6. Check if the board is now full (draw condition)
          7. Schedule the AI's response after a short delay (lets GUI repaint)

        Args:
            c (int): Column index the human chose to play in.
        """
        r = next_row(self.board, c)               # find the lowest empty row
        drop(self.board, r, c, HUMAN)             # place the human disc
        self.h_score  = count_fours(self.board, HUMAN)
        self.ai_score = count_fours(self.board, AI)
        console_board(self.board)                 # print board to terminal
        self._redraw_board()
        self.hpanel.update(self.board, self.hfn)

        if full(self.board):
            self._end()
            return

        # Hand the turn to AI and trigger its move after 80ms
        # The delay gives tkinter time to repaint the board before the search starts
        self.turn = AI
        self._status("AI is thinking...", CGR)
        self.root.after(80, self._ai_play)

    def _ai_play(self):
        """
        Execute the AI's turn.

        Steps performed:
          1. Run the selected search algorithm (minimax/alphabeta/expected)
          2. Print the full search tree to the terminal
          3. Place the AI's disc on the board
          4. Recount completed fours for both players
          5. Print the updated board and heuristic details to the terminal
          6. Save experiment data to connect4_results.csv
          7. Refresh all three GUI panels (board, tree, heuristic)
          8. Update the last-move stats labels
          9. Check for draw condition (board full)
         10. Return the turn to the human
        """
        # Run the AI search -- this is where all the computation happens
        col, nodes, ms, tree = run_ai(self.board, self.alg, self.k, self.hfn)

        # Required console output: full tree and summary line
        console_tree(tree, self.k)
        print(f"  AI chose col={col}  |  nodes expanded={nodes}  |  time={ms:.1f}ms")

        # Place the AI's disc and update game state
        if col is not None and valid(self.board, col):
            r = next_row(self.board, col)
            drop(self.board, r, col, AI)
            self.h_score  = count_fours(self.board, HUMAN)
            self.ai_score = count_fours(self.board, AI)
            console_board(self.board)
            console_heuristic(self.board, self.hfn)

            # Append one row to the experiment CSV for later analysis
            append_experiment_result(
                self.alg, self.hfn_name, self.k, nodes, ms, col, self.board, self.hfn)
            print("  Saved report row to connect4_results.csv\n")

        # Refresh all three GUI panels with the updated board and tree
        self._redraw_board()
        self.hpanel.update(self.board, self.hfn)
        self.tree_cv.update_tree(tree, self.k, self.alg, nodes, ms)

        # Update the last-move performance stats in the right panel
        self._lnodes.config(text=f"nodes:  {nodes}")
        self._ltime .config(text=f"time:   {ms:.1f} ms")
        self._lcol  .config(text=f"column: {col}")

        # Check if the board is now full after the AI's move (draw condition)
        if full(self.board):
            self._end()
            return

        # Return the turn to the human player
        self.turn = AI if col is None else HUMAN
        self._status(f"AI played col {col}  |  your turn", CW)

    def _end(self):
        """
        Handle the end of the game when the board becomes full.
        Compares completed-fours counts to determine the winner,
        shows the result in the status bar and as an overlay on the board,
        and prints the final result to the terminal.
        """
        self.over = True

        # Determine winner by comparing completed fours counts
        if   self.h_score > self.ai_score: msg, fg = "You win!", CY
        elif self.ai_score > self.h_score: msg, fg = "AI wins!", CR
        else:                              msg, fg = "Draw!",     CG

        # Update the status bar with the result
        self._status(
            f"{msg}  (H={self.h_score}  AI={self.ai_score})  |  << Menu to restart", fg)

        # Print final result to the terminal
        print(f"\n{'='*40}\n  {msg}  Human={self.h_score}  AI={self.ai_score}\n{'='*40}\n")

        # Draw a result overlay box centred on the board canvas
        self.cv.create_rectangle(BW//2 - 150, BH//2 - 36, BW//2 + 150, BH//2 + 36,
                                 fill=CP, outline=CW, width=2)
        self.cv.create_text(BW//2, BH//2 - 10, text=msg,
                            fill=fg, font=("Courier", 20, "bold"))
        self.cv.create_text(BW//2, BH//2 + 18, text="<< Menu to play again",
                            fill=CW, font=("Courier", 10))

    def _clear(self):
        """
        Destroy all child widgets of the root window.
        Called before switching between the menu screen and the game screen,
        ensuring no old widgets remain visible underneath the new layout.
        """
        for w in self.root.winfo_children():
            w.destroy()


# ══════════════════════════════════════════════════════════════
#  SECTION 10: ENTRY POINT
#  Creates the tkinter root window, instantiates the App class,
#  and starts the GUI event loop. All game logic flows from
#  App.__init__ through the menu and game methods.
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    root = tk.Tk()   # create the main application window
    App(root)        # hand control to the App -- shows the menu immediately
    root.mainloop()  # start the tkinter event loop (runs until window is closed)