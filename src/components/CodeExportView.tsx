import { useState } from 'react';
import JSZip from 'jszip';
import { Check, Copy, Download, FileCode2, FolderGit2 } from 'lucide-react';

import appPy from '../../streamlit_project/app.py?raw';
import modelPy from '../../streamlit_project/model.py?raw';
import trainModelPy from '../../streamlit_project/train_model.py?raw';
import requirementsTxt from '../../streamlit_project/requirements.txt?raw';
import readmeMd from '../../streamlit_project/README.md?raw';
import gitignoreTxt from '../../streamlit_project/.gitignore?raw';

interface ProjectFile {
  name: string;
  role: string;
  content: string;
}

const PROJECT_FILES: ProjectFile[] = [
  {
    name: 'app.py',
    role: 'Streamlit UI, @st.cache_resource loader, Plotly charts, Reset & session state',
    content: appPy,
  },
  {
    name: 'model.py',
    role: 'Locked feature order, validation, friendly Joblib error handling & inference',
    content: modelPy,
  },
  {
    name: 'train_model.py',
    role: 'Deterministic dataset, scikit-learn Pipeline, 5-fold CV & joblib.dump()',
    content: trainModelPy,
  },
  {
    name: 'requirements.txt',
    role: 'Pinned dependencies for local execution & Streamlit Community Cloud',
    content: requirementsTxt,
  },
  {
    name: 'README.md',
    role: 'Local setup commands and Streamlit Community Cloud deployment guide',
    content: readmeMd,
  },
  {
    name: '.gitignore',
    role: 'Python cache, virtual environment, OS, and Streamlit secrets exclusions',
    content: gitignoreTxt,
  },
];

export function CodeExportView() {
  const [activeFileName, setActiveFileName] = useState<string>('app.py');
  const [copied, setCopied] = useState(false);
  const [downloading, setDownloading] = useState(false);

  const activeFile =
    PROJECT_FILES.find((file) => file.name === activeFileName) ?? PROJECT_FILES[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownloadZip = async () => {
    setDownloading(true);
    try {
      const zip = new JSZip();
      const folder = zip.folder('churnlens-retention-ml-streamlit');
      for (const file of PROJECT_FILES) {
        folder?.file(file.name, file.content);
      }
      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = 'churnlens-retention-ml-streamlit.zip';
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      URL.revokeObjectURL(url);
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between border-b border-slate-200 pb-6">
        <div className="max-w-2xl">
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
            Python Streamlit & GitHub Package
          </h1>
          <p className="mt-2 text-sm text-slate-600 leading-relaxed">
            Ready-to-push Python repository matching this exact ML pipeline, feature order,
            and validation rules. Download as a ZIP, run <span className="font-mono text-slate-900">train_model.py</span> to generate{' '}
            <span className="font-mono text-slate-900">model.joblib</span>, and deploy directly on Streamlit Community Cloud.
          </p>
        </div>

        <button
          type="button"
          onClick={handleDownloadZip}
          disabled={downloading}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#0F4C81] px-4 py-2.5 text-sm font-medium text-white hover:bg-[#0C3D68] disabled:bg-slate-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start lg:self-auto"
        >
          <Download className="h-4 w-4" />
          {downloading ? 'Preparing ZIP...' : 'Download project (.zip)'}
        </button>
      </div>

      {/* File Viewer */}
      <section className="rounded-xl bg-white border border-slate-200 overflow-hidden">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3 border-b border-slate-200 bg-slate-50/70 px-4 py-3">
          <div className="flex flex-wrap items-center gap-1">
            {PROJECT_FILES.map((file) => {
              const active = file.name === activeFile.name;
              return (
                <button
                  key={file.name}
                  type="button"
                  onClick={() => {
                    setActiveFileName(file.name);
                    setCopied(false);
                  }}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'bg-white text-slate-900 shadow-sm border border-slate-200'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                  }`}
                >
                  <FileCode2 className="h-3.5 w-3.5 shrink-0" />
                  {file.name}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start md:self-auto"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-green-700" />
                Copied
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                Copy file
              </>
            )}
          </button>
        </div>

        <div className="px-5 py-2.5 border-b border-slate-100 text-xs text-slate-500">
          {activeFile.role}
        </div>

        <pre className="p-5 overflow-x-auto bg-[#0F172A] text-slate-100 text-xs font-mono leading-relaxed max-h-[520px]">
          <code>{activeFile.content}</code>
        </pre>
      </section>

      {/* Deployment Quickstart */}
      <section className="rounded-xl bg-white border border-slate-200 p-6 space-y-5">
        <div className="flex items-center gap-2">
          <FolderGit2 className="h-5 w-5 text-[#0F4C81]" />
          <h2 className="text-base font-semibold text-slate-900">
            Local execution & Streamlit Community Cloud deployment
          </h2>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-2.5">
            <h3 className="text-sm font-semibold text-slate-900">
              1. Run locally & generate model.joblib
            </h3>
            <pre className="rounded-lg bg-slate-900 text-slate-100 p-4 text-xs font-mono overflow-x-auto leading-relaxed">
{`pip install -r requirements.txt
python train_model.py
streamlit run app.py`}
            </pre>
          </div>

          <div className="space-y-2.5">
            <h3 className="text-sm font-semibold text-slate-900">
              2. Deploy on Streamlit Community Cloud
            </h3>
            <ol className="text-sm text-slate-600 space-y-2 list-decimal list-inside leading-relaxed">
              <li>Push all downloaded files plus the generated <span className="font-mono text-slate-900">model.joblib</span> to GitHub.</li>
              <li>Open <span className="font-medium text-slate-900">share.streamlit.io</span> and connect your GitHub account.</li>
              <li>Select your repository, branch (<span className="font-mono text-slate-900">main</span>), and main file path (<span className="font-mono text-slate-900">app.py</span>).</li>
              <li>Click <strong className="text-slate-900">Deploy</strong> — dependencies install automatically from <span className="font-mono text-slate-900">requirements.txt</span>.</li>
            </ol>
          </div>
        </div>
      </section>
    </div>
  );
}
