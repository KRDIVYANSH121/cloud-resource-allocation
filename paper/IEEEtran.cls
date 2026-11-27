%% IEEEtran.cls 2026/11/23 version V1.8b / Compatibility Class
%% Adapted for Cloud Resource Allocation Research Paper
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{IEEEtran}[2026/11/23 V1.8b IEEE Conference LaTeX class]

\DeclareOption{conference}{\def\@conference{1}}
\DeclareOption{journal}{\def\@journal{1}}
\DeclareOption{technote}{\def\@technote{1}}
\DeclareOption{draft}{\PassOptionsToClass{draft}{article}}
\DeclareOption{final}{\PassOptionsToClass{final}{article}}
\DeclareOption{10pt}{\PassOptionsToClass{10pt}{article}}
\DeclareOption{11pt}{\PassOptionsToClass{11pt}{article}}
\DeclareOption{12pt}{\PassOptionsToClass{12pt}{article}}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}

\ExecuteOptions{10pt,conference}
\ProcessOptions\relax

\LoadClass[10pt,twocolumn]{article}

%% Page geometry for IEEE conference format
\RequirePackage[margin=0.75in,top=0.75in,bottom=1.0in,columnsep=0.25in]{geometry}
\RequirePackage{times}

\def\IEEEoverridecommandlockouts{}
\def\IEEEpubid#1{}

%% Author block formatting
\def\IEEEauthorblockN#1{{\bfseries #1}\par\vskip 2pt}
\def\IEEEauthorblockA#1{{\normalsize\itshape #1}\par\vskip 6pt}
\def\and{\hskip 1.5em \relax}

%% IEEE keywords
\def\IEEEkeywords{\par\vskip 0.5em\noindent{\bfseries\textit{Index Terms}---}}
\def\endIEEEkeywords{\par\vskip 0.5em}

%% IEEEPARstart
\def\IEEEPARstart#1#2{{\noindent\Huge #1}{\normalsize\scshape #2}}

%% Abstract styling
\renewenvironment{abstract}{%
  \par\vskip 0.5em\noindent{\bfseries\textit{Abstract}---}\ignorespaces
}{\par\vskip 0.5em}

%% Section heading formatting
\renewcommand\section{\@startsection {section}{1}{\z@}%
  {-2.5ex \@plus -1ex \@minus -.2ex}%
  {1.0ex \@plus.2ex}%
  {\normalfont\normalsize\scshape\centering}}

\renewcommand\subsection{\@startsection{subsection}{2}{\z@}%
  {-1.5ex\@plus -1ex \@minus -.2ex}%
  {0.5ex \@plus .2ex}%
  {\normalfont\normalsize\itshape}}

\renewcommand\subsubsection{\@startsection{subsubsection}{3}{\z@}%
  {-1.0ex\@plus -0.5ex \@minus -.2ex}%
  {0.3ex \@plus .1ex}%
  {\normalfont\normalsize\itshape}}

\pagestyle{empty}
\endinput
