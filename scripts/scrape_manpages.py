"""
Extract man pages from man7.org (works on any OS, including Windows).

Official data sources:
- https://man7.org/linux/man-pages/
- https://www.gnu.org/software/coreutils/manual/
- https://www.freedesktop.org/software/systemd/man/latest/
"""
import os
import sys
import time

import requests
from bs4 import BeautifulSoup

# Man page URL patterns — official sources
MAN_PAGE_URLS = {
    # Default: try man7.org sections 1 and 8
    "default": [
        "https://man7.org/linux/man-pages/man1/{cmd}.1.html",
        "https://man7.org/linux/man-pages/man8/{cmd}.8.html",
    ],
    # systemd commands — freedesktop.org
    "systemctl": ["https://www.freedesktop.org/software/systemd/man/latest/systemctl.html"],
    "journalctl": ["https://www.freedesktop.org/software/systemd/man/latest/journalctl.html"],
    "service": ["https://man7.org/linux/man-pages/man8/service.8.html"],
}

# Target commands — official Linux utilities
DEFAULT_COMMANDS = [
    # System Logs
    "dmesg", "journalctl",
    # Service Management
    "systemctl", "service",
    # Disk & Storage
    "lsblk", "fdisk", "mount", "df", "du",
    # Network
    "ip", "ss", "ping", "curl", "netstat",
    # Process Management
    "ps", "top", "kill", "nice",
    # File Operations
    "find", "grep", "awk", "sed", "chmod", "chown", "ls", "cp", "mv", "rm",
    # Package Management
    "apt", "dpkg",
]


def parse_manpage_html(html: str) -> str:
    """
    Extract plain text from a man page HTML page.

    Args:
        html: Raw HTML string from man7.org or freedesktop.org.

    Returns:
        Clean plain text of the man page.
    """
    soup = BeautifulSoup(html, "html.parser")

    body = soup.find("body")
    if not body:
        return soup.get_text()

    # Detect page type by checking if <pre> tags are direct children of body
    # (man7.org style) vs nested in divs (freedesktop.org style)
    direct_pre = [c for c in body.children if getattr(c, "name", None) == "pre"]

    if direct_pre:
        # man7.org: <pre> tags and <h2>/<h3> headers are direct body children
        parts = []
        for element in body.children:
            tag_name = getattr(element, "name", None)
            if tag_name == "pre":
                parts.append(element.get_text())
            elif tag_name in ("h2", "h3"):
                parts.append("\n" + element.get_text().strip() + "\n")
        result = "\n".join(parts)
        if result.strip():
            return result

    # freedesktop.org / generic: walk h2 sections and collect text
    h2s = soup.find_all("h2")
    if h2s:
        parts = []
        for h2 in h2s:
            # Normalize header: remove ¶, uppercase to match man page convention
            header = h2.get_text().strip().replace("¶", "").upper()
            parts.append(f"\n{header}\n")
            # Collect all siblings until next h2
            sibling = h2.find_next_sibling()
            while sibling and sibling.name != "h2":
                text = sibling.get_text()
                if text.strip():
                    parts.append(text)
                sibling = sibling.find_next_sibling()
        result = "\n".join(parts)
        if result.strip():
            return result

    return body.get_text()


def scrape_command(command: str, output_dir: str) -> bool:
    """
    Fetch a single man page from the web and save as .txt.

    Tries command-specific URLs first, then falls back to default man7.org patterns.

    Args:
        command: The Linux command name (e.g., "systemctl").
        output_dir: Directory to write the .txt file into.

    Returns:
        True if fetch succeeded, False otherwise.
    """
    output_path = os.path.join(output_dir, f"{command}.txt")

    # Get URL list for this command
    urls = MAN_PAGE_URLS.get(command, MAN_PAGE_URLS["default"])

    for url_template in urls:
        url = url_template.format(cmd=command)
        try:
            response = requests.get(url, timeout=30)

            if response.status_code != 200:
                continue

            text = parse_manpage_html(response.text)

            if not text.strip():
                continue

            os.makedirs(output_dir, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(text)

            print(f"[OK]   {command} -> {output_path}", file=sys.stderr)
            return True

        except requests.RequestException as e:
            print(f"[WARN] {command} ({url}): {e}", file=sys.stderr)
            continue

    print(f"[SKIP] No man page found for: {command}", file=sys.stderr)
    return False


def scrape_commands(commands: list[str], output_dir: str, delay: float = 0.5) -> dict[str, bool]:
    """
    Fetch man pages for a list of commands.

    Args:
        commands: List of Linux command names.
        output_dir: Directory to write .txt files into.
        delay: Seconds to wait between requests (be polite to man7.org).

    Returns:
        Dict mapping command name to success/failure boolean.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    for i, cmd in enumerate(commands):
        results[cmd] = scrape_command(cmd, output_dir)
        if i < len(commands) - 1 and delay > 0:
            time.sleep(delay)
    return results


if __name__ == "__main__":
    output = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    print(f"Scraping {len(DEFAULT_COMMANDS)} man pages...", file=sys.stderr)
    results = scrape_commands(DEFAULT_COMMANDS, output)
    success = sum(1 for v in results.values() if v)
    print(f"\nDone. {success}/{len(DEFAULT_COMMANDS)} pages fetched -> {output}", file=sys.stderr)
