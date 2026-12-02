# Generate a self-hosted repository card SVG matching the KRISHI-DRISHTI README theme.
# Runs on Windows PowerShell 5.1 and PowerShell 7 (ubuntu-latest).

[CmdletBinding()]
param(
    [string]$Owner = 'gautamkr0104',
    [string]$Repo = 'KRISHI-DRISHTI',
    [string]$OutPath = 'assets/repo_card.svg',
    [string]$Token = $env:GITHUB_TOKEN
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
} catch {
}

$headers = @{
    'User-Agent' = 'krishi-drishti-repo-card'
    Accept       = 'application/vnd.github+json'
}
if (-not [string]::IsNullOrWhiteSpace($Token)) {
    $headers['Authorization'] = "Bearer $Token"
}

$info = Invoke-RestMethod -Uri "https://api.github.com/repos/$Owner/$Repo" -Headers $headers

$langPalette = @{
    'Python'     = '#3572A5'
    'C++'        = '#f34b7d'
    'C'          = '#555555'
    'TypeScript' = '#3178c6'
    'JavaScript' = '#f1e05a'
    'Go'         = '#00ADD8'
}

$repoName = [System.Security.SecurityElement]::Escape([string]$info.name)
$rawDesc = if ($info.description) { [string]$info.description } else { 'Offline edge-AI handheld wand and microclimate telemetry.' }
$lang = if ($info.language) { [string]$info.language } else { 'Python' }
$langColor = if ($langPalette.ContainsKey($lang)) { $langPalette[$lang] } else { '#00E676' }
$stars = [int]$info.stargazers_count
$forks = [int]$info.forks_count

# Wrap description cleanly into at most two lines (~66 chars/line)
$words = $rawDesc -split '\s+'
$line1 = ''
$line2 = ''
foreach ($w in $words) {
    if ($line1.Length -eq 0) {
        $line1 = $w
    } elseif (($line1.Length + 1 + $w.Length) -le 66 -and $line2.Length -eq 0) {
        $line1 = "$line1 $w"
    } elseif ($line2.Length -eq 0) {
        $line2 = $w
    } elseif (($line2.Length + 1 + $w.Length) -le 66) {
        $line2 = "$line2 $w"
    } else {
        if (-not $line2.EndsWith('...')) { $line2 = "$line2..." }
        break
    }
}

$desc1 = [System.Security.SecurityElement]::Escape($line1)
$desc2 = [System.Security.SecurityElement]::Escape($line2)
$langEsc = [System.Security.SecurityElement]::Escape($lang)

$svg = @"
<svg width="480" height="140" viewBox="0 0 480 140" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="$repoName Repo Card">
  <rect x="0.75" y="0.75" rx="6" width="478.5" height="138.5" fill="#1a1b27" stroke="#00E676" stroke-width="1.5"/>

  <!-- Repository Icon + Title -->
  <g transform="translate(22, 20)">
    <path fill="#00E5FF" fill-rule="evenodd" d="M2 2.5A2.5 2.5 0 014.5 0h8.75a.75.75 0 01.75.75v12.5a.75.75 0 01-.75.75h-2.5a.75.75 0 110-1.5h1.75v-2h-8a1 1 0 00-.714 1.7.75.75 0 01-1.072 1.05A2.495 2.495 0 012 11.5v-9zm10.5-1V9h-8c-.356 0-.694.074-1 .208V2.5a1 1 0 011-1h8zM5 12.25v3.25a.25.25 0 00.4.2l1.45-1.087a.25.25 0 01.3 0L8.6 15.7a.25.25 0 00.4-.2v-3.25a.25.25 0 00-.25-.25h-3.5a.25.25 0 00-.25.25z"/>
    <text x="24" y="13" font-family="'Segoe UI', Ubuntu, Sans-Serif" font-size="17" font-weight="700" fill="#00E676">$repoName</text>
  </g>

  <!-- Description -->
  <text x="22" y="57" font-family="'Segoe UI', Ubuntu, Sans-Serif" font-size="13" fill="#a9b1d6">$desc1</text>
  <text x="22" y="76" font-family="'Segoe UI', Ubuntu, Sans-Serif" font-size="13" fill="#a9b1d6">$desc2</text>

  <!-- Footer Metrics -->
  <g transform="translate(22, 106)" font-family="'Segoe UI', Ubuntu, Sans-Serif" font-size="12.5" fill="#a9b1d6">
    <circle cx="6" cy="-4" r="5.5" fill="$langColor"/>
    <text x="17" y="0" font-weight="600">$langEsc</text>

    <g transform="translate(95, -12)">
      <path fill="#00E5FF" fill-rule="evenodd" d="M8 .25a.75.75 0 01.673.418l1.882 3.815 4.21.612a.75.75 0 01.416 1.279l-3.046 2.97.719 4.192a.75.75 0 01-1.088.791L8 12.347l-3.766 1.98a.75.75 0 01-1.088-.79l.72-4.194L.818 6.374a.75.75 0 01.416-1.28l4.21-.611L7.327.668A.75.75 0 018 .25z"/>
      <text x="20" y="12" fill="#a9b1d6">$stars</text>
    </g>

    <g transform="translate(155, -12)">
      <path fill="#00E5FF" fill-rule="evenodd" d="M5 3.25a.75.75 0 11-1.5 0 .75.75 0 011.5 0zm0 2.122a2.25 2.25 0 10-1.5 0v.878A2.25 2.25 0 005.75 8.5h1.5v2.128a2.251 2.251 0 101.5 0V8.5h1.5a2.25 2.25 0 002.25-2.25v-.878a2.25 2.25 0 10-1.5 0v.878a.75.75 0 01-.75.75h-4.5A.75.75 0 015 6.25v-.878zm3.75 7.378a.75.75 0 11-1.5 0 .75.75 0 011.5 0zm3-8.75a.75.75 0 100-1.5.75.75 0 000 1.5z"/>
      <text x="18" y="12" fill="#a9b1d6">$forks</text>
    </g>
  </g>
</svg>
"@

$parent = Split-Path -Parent $OutPath
if ($parent -and -not (Test-Path -LiteralPath $parent)) {
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
}
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText($OutPath, $svg.Trim() + "`n", $utf8)
Write-Host "Generated $OutPath (name=$repoName, lang=$lang, stars=$stars, forks=$forks)"
