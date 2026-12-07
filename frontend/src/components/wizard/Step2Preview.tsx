import { useState, useLayoutEffect, useRef } from "react"
import { GeneratedPaper, GeneratedQuestion } from "@/types/paper"
import { aionAPI } from "@/lib/aion-api"
import { Button } from "@/components/ui/button"
import { MathText } from "@/components/MathText"
import { ArrowLeft, Printer, RefreshCw, LayoutGrid, FileDown, Loader2 } from "lucide-react"
import { Spinner } from "@/components/ui/spinner"

// ---------------------------------------------------------------------------
// Types — the backend returns questions that may carry structured sub-questions.
// These extend the flat wire schema (GeneratedQuestion) with optional richer
// fields. When the backend omits them, we fall back to the flat `text` field.
// ---------------------------------------------------------------------------

export interface SubQuestion {
  label: string
  text: string
  marks: number
  co: string
  rbt: string
  parts?: string[]
  images?: string[]
}

/** GeneratedQuestion optionally carrying structured sub-questions & figures. */
export type QuestionWithSubs = GeneratedQuestion & {
  subQuestions?: SubQuestion[]
  images?: string[]
}

export function Step2Preview({
  paper,
  setPaper,
  allPapers = [],
  setAllPapers,
  onBack,
  onRegenerate,
}: {
  paper: GeneratedPaper,
  setPaper: (p: GeneratedPaper) => void,
  allPapers?: GeneratedPaper[],
  setAllPapers?: (papers: GeneratedPaper[]) => void,
  onBack: () => void,
  onRegenerate?: () => Promise<GeneratedPaper | null>,
}) {
  const [selectedPaperIdx, setSelectedPaperIdx] = useState(0)
  const [viewMode, setViewMode] = useState<"single" | "compare">("single")
  const [isRegenerating, setIsRegenerating] = useState(false)
  const [regeneratingSlot, setRegeneratingSlot] = useState<number | null>(null)
  const [isExportingDocx, setIsExportingDocx] = useState(false)
  const [isExportingPdf, setIsExportingPdf] = useState(false)

  const handleRegenerateSlot = async (qNo: number) => {
    if (!paper.paper_id) return
    setRegeneratingSlot(qNo)
    try {
      const res = await aionAPI.regenerateSlot({ paper_id: paper.paper_id, question_number: qNo })
      if (res.success && res.paper) {
        const updatedQs = (res.paper.modules || []).flatMap((m: any) =>
          (m.questions || []).map((q: any) => ({
            qNo: q.question_number || q.mq_index,
            text: q.sub_questions?.[0]?.text || "",
            marks: q.marks,
            co: q.co,
            rbt: q.bloom,
            sectionNumber: m.module_index,
            isOrQuestion: (q.question_number || 1) % 2 === 0,
            subQuestions: (q.sub_questions || []).map((sp: any) => ({
              label: sp.label || sp.letter,
              text: sp.text,
              marks: sp.marks,
              co: sp.co,
              rbt: sp.bloom,
              images: (sp.image_url || sp.image_path) ? [sp.image_url || sp.image_path] : undefined,
            })),
          }))
        )
        setPaper({ ...paper, rawPaper: res.paper, paper_status: res.paper_status, qaReport: res.qa_report, questions: updatedQs })
      }
    } catch (err: any) {
      alert(err?.message || "Slot regeneration failed; original question preserved.")
    } finally {
      setRegeneratingSlot(null)
    }
  }

  const handleRegenerate = async () => {
    if (!onRegenerate) return
    setIsRegenerating(true)
    try {
      const newPaper = await onRegenerate()
      if (newPaper && setAllPapers) {
        const updated = [...allPapers, newPaper]
        setAllPapers(updated)
        setSelectedPaperIdx(updated.length - 1)
        setPaper(newPaper)
      }
    } finally {
      setIsRegenerating(false)
    }
  }
  const { config, questions, courseOutcomes, coCoverage, syllabusCoverage } = paper
  const isSEE = config.examType === 'SEE'

  const handlePrint = () => {
    window.print()
  }

  const handleExportPdf = async () => {
    try {
      setIsExportingPdf(true)
      const payload = paper.rawPaper || paper
      const blob = await aionAPI.downloadPdf(payload)
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `${config.subjectCode || 'VTU'}_${config.examType || 'IA'}_QuestionPaper.pdf`
      document.body.appendChild(a)
      a.click()
      a.remove()
      window.URL.revokeObjectURL(url)
    } catch (err: any) {
      alert(err?.message || 'Failed to export PDF.')
    } finally {
      setIsExportingPdf(false)
    }
  }

  const handleExportDocx = async () => {
    try {
      setIsExportingDocx(true)
      const payload = paper.rawPaper || paper
      const blob = await aionAPI.exportDocx(payload)
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      const subjectCode = config.subjectCode || 'VTU'
      const examType = config.examType || 'IA'
      a.download = `${subjectCode}_${examType}_QuestionPaper.docx`
      document.body.appendChild(a)
      a.click()
      a.remove()
      window.URL.revokeObjectURL(url)
    } catch (err) {
      console.error('Failed to export docx:', err)
      alert('Failed to export Word document. Please try again.')
    } finally {
      setIsExportingDocx(false)
    }
  }

  // Edit the text of a single sub-question within a question block.
  const updateSubText = (qNo: number, subIndex: number, newText: string) => {
    const newQuestions = (questions as QuestionWithSubs[]).map(q => {
      if (q.qNo !== qNo || !q.subQuestions) return q
      const subQuestions = q.subQuestions.map((s, i) =>
        i === subIndex ? { ...s, text: newText } : s
      )
      return { ...q, subQuestions }
    })
    setPaper({ ...paper, questions: newQuestions })
  }

  // Edit the text of a single Course Outcome (CO).
  const updateCO = (index: number, newText: string) => {
    const currentCOs = (courseOutcomes && courseOutcomes.length > 0)
      ? [...courseOutcomes]
      : [
          "Understand fundamental concepts and theoretical foundations",
          "Apply analytical methods and problem-solving techniques",
          "Implement algorithms and system architectures",
          "Analyze performance tradeoffs and design alternatives",
          "Evaluate solution quality and system specifications",
        ]
    currentCOs[index] = newText
    setPaper({ ...paper, courseOutcomes: currentCOs })
  }

  return (
    <div className="max-w-[21cm] mx-auto animate-in fade-in pb-20 print:pb-0">

      {/* Editor Controls - Hidden in print */}
      <div className="flex items-center justify-between mb-6 print:hidden">
        <div>
          <h2 className="text-2xl font-bold text-slate-800">Preview & Review</h2>
          <p className="text-sm text-slate-600">Review the generated paper. Click any question text to edit before exporting.</p>
        </div>
        <div className="flex gap-3">
          <Button variant="outline" onClick={onBack}>
            <ArrowLeft className="mr-2 h-4 w-4" /> Back to Editor
          </Button>
          <Button variant="outline" onClick={handleExportDocx} disabled={isExportingDocx}>
            {isExportingDocx ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Exporting...
              </>
            ) : (
              <>
                <FileDown className="mr-2 h-4 w-4 text-blue-600" /> Export DOCX
              </>
            )}
          </Button>
          <Button onClick={handleExportPdf} disabled={isExportingPdf}>
            {isExportingPdf ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Exporting PDF...
              </>
            ) : (
              <>
                <FileDown className="mr-2 h-4 w-4" /> Export PDF
              </>
            )}
          </Button>
          <Button variant="outline" onClick={handlePrint}>
            <Printer className="mr-2 h-4 w-4" /> Print
          </Button>
        </div>
      </div>

      {/* Validation Status & Slot-Level Regeneration Controls */}
      <div className="mb-4 p-3 rounded-md border bg-white flex flex-wrap items-center justify-between gap-2 print:hidden">
        <div className="text-xs text-slate-700">
          <span className="font-semibold">Validation Status:</span>{" "}
          <span className={paper.paper_status === "OK" ? "text-emerald-700 font-semibold" : "text-amber-700 font-semibold"}>
            {paper.paper_status || "OK"}
          </span>
          {paper.qaReport && (
            <span className="ml-2 text-slate-500">
              ({paper.qaReport.validated_slots ?? questions.length}/{paper.qaReport.planned_slots ?? questions.length} slots validated)
            </span>
          )}
        </div>
        {paper.paper_id && (
          <div className="flex flex-wrap items-center gap-1">
            <span className="text-xs text-slate-500 mr-1">Regenerate slot:</span>
            {questions.map((q) => (
              <Button
                key={q.qNo}
                variant="outline"
                size="sm"
                className="h-7 px-2 text-xs"
                disabled={regeneratingSlot === q.qNo}
                onClick={() => handleRegenerateSlot(q.qNo)}
              >
                {regeneratingSlot === q.qNo ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <>
                    <RefreshCw className="h-3 w-3 mr-1" /> Q{q.qNo}
                  </>
                )}
              </Button>
            ))}
          </div>
        )}
      </div>

      {/* PAPER PREVIEW - A4 SIZE APPROXIMATION */}
      <div className="bg-white p-8 md:p-12 shadow-sm border border-slate-200 print:shadow-none print:border-none print:p-0">

        {/* Header Section — college identity with logos on both sides */}
        <div className="border-b-2 border-black pb-3 mb-4">
          <div className="flex items-start justify-between gap-4">
            {/* Left: college logo + name */}
            <div className="flex items-start gap-3 flex-1">
              <img src="/dsatm-logo.png" alt="DSATM logo" className="w-16 h-16 object-contain shrink-0" />
              <div className="leading-tight">
                <h1 className="text-base font-bold text-black">Dayananda Sagar Academy of Technology &amp; Management</h1>
                <p className="text-xs text-black">(Autonomous Institute under VTU)</p>
              </div>
            </div>

            {/* Right: accreditation block + IQAC seal */}
            <div className="flex items-start gap-2 shrink-0">
              <div className="text-[0.6rem] text-black leading-snug border-l border-black pl-2">
                <p>Affiliated to <span className="text-red-600 font-semibold">VTU</span></p>
                <p>Approved by <span className="text-red-600 font-semibold">AICTE</span></p>
                <p>Accredited by <span className="text-red-600 font-semibold">NAAC</span> with <span className="text-red-600 font-semibold">A+</span> Grade</p>
                <p>4 Programs Accredited by <span className="text-red-600 font-semibold">NBA</span></p>
                <p>(CSE, ISE, ECE, MECH)</p>
              </div>
              <div className="flex flex-col items-center">
                <img src="/iqac-seal.jpg" alt="IQAC seal" className="w-12 h-12 object-contain" />
                <span className="text-[0.55rem] font-bold text-black mt-0.5">IQAC, DSATM</span>
              </div>
            </div>
          </div>
        </div>

        {/* USN Row */}
        <div className="flex justify-end items-center mb-4">
          <div className="flex items-center gap-2">
            <span className="font-bold text-black text-sm">USN:</span>
            <div className="flex">
              {Array.from({length: 10}).map((_, i) => (
                <div key={i} className="w-6 h-6 border border-black" />
              ))}
            </div>
          </div>
        </div>

        <div className="text-center mb-4">
          <h2 className="text-lg font-bold text-black">Department of {config.institutionDepartment}</h2>
        </div>

        {/* Metadata Table */}
        <div className="mb-4">
          <div className="text-center font-bold text-black border border-black border-b-0 py-1 text-sm">
            {config.examType === 'SEE' ? 'Semester End Examination' :
             config.examType === 'IAT1' ? 'First Internal Assessment Test (IAT-1)' :
             'Second Internal Assessment Test (IAT-2)'}
          </div>
          <table className="w-full border-collapse border border-black text-xs text-black">
            <tbody>
              <tr>
                <td className="border border-black p-1 font-bold w-[15%]">Subject:</td>
                <td className="border border-black p-1 w-[35%]">{config.subjectName}</td>
                <td className="border border-black p-1 font-bold w-[15%]">Subject Code:</td>
                <td className="border border-black p-1 w-[35%]">{config.subjectCode}</td>
              </tr>
              <tr>
                <td className="border border-black p-1 font-bold">Semester:</td>
                <td className="border border-black p-1">{config.semester}</td>
                <td className="border border-black p-1 font-bold">Max. Marks:</td>
                <td className="border border-black p-1">{config.maxMarks}</td>
              </tr>
              <tr>
                <td className="border border-black p-1 font-bold">Batch:</td>
                <td className="border border-black p-1">{config.batch}</td>
                <td className="border border-black p-1 font-bold">Duration:</td>
                <td className="border border-black p-1">{config.duration}</td>
              </tr>
              <tr>
                <td className="border border-black p-1 font-bold">Date of IAT:</td>
                <td className="border border-black p-1">{config.dateOfExam || '____/____/______'}</td>
                <td className="border border-black p-1 font-bold leading-tight">Teaching Department:</td>
                <td className="border border-black p-1">{config.institutionDepartment}</td>
              </tr>
              <tr>
                <td className="border border-black p-1 font-bold">RBT Levels:</td>
                <td colSpan={3} className="border border-black p-1">L1-Remember, L2-Understand, L3-Apply, L4-Analyze, L5-Evaluate, L6-Create</td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Instruction */}
        <div className="text-center italic font-semibold text-sm text-black mb-3">
          Note: {isSEE
            ? 'Answer any FIVE full questions, choosing at least ONE question from each MODULE.'
            : 'Answer any FIVE full questions, choosing ONE full question from each MODULE.'}
        </div>

        {/* Questions Table — table-fixed keeps columns stable; cells auto-expand in height */}
        <table className="w-full table-fixed border-collapse border border-black text-sm text-black mb-8 break-inside-auto">
          <thead>
            <tr>
              <th className="border border-black p-1 w-[8%]">Q No</th>
              <th className="border border-black p-1 w-[68%]">Questions</th>
              <th className="border border-black p-1 w-[8%]">Marks</th>
              <th className="border border-black p-1 w-[8%]">CO's</th>
              <th className="border border-black p-1 w-[8%]">BL</th>
            </tr>
          </thead>
          <tbody>
            {renderQuestions(questions as QuestionWithSubs[], updateSubText, isSEE)}
          </tbody>
        </table>

        {/* Course Outcomes */}
        <div className="mb-6 print-break-inside-avoid">
          <h3 className="font-bold text-sm text-black mb-2">Course Outcomes (COs): At the end of the Course, the Student will be able to:</h3>
          <table className="w-full border-collapse border border-black text-xs text-black">
            <tbody>
              {((courseOutcomes && courseOutcomes.length > 0) ? courseOutcomes : [
                "Understand fundamental concepts and theoretical foundations",
                "Apply analytical methods and problem-solving techniques",
                "Implement algorithms and system architectures",
                "Analyze performance tradeoffs and design alternatives",
                "Evaluate solution quality and system specifications",
              ]).map((co, i) => (
                <tr key={i}>
                  <td className="border border-black p-1 font-bold w-[10%] text-center align-top">CO{i+1}</td>
                  <td className="border border-black p-1">
                    <AutoGrowTextarea
                      value={co}
                      onChange={v => updateCO(i, v)}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Coverage Tables side-by-side — visible only in preview, removed on export/print */}
        <div className="flex gap-4 print-break-inside-avoid print:hidden">
          <div className="flex-1">
            <h3 className="font-bold text-sm text-black mb-2 text-center">Percentage of CO Coverage</h3>
            <table className="w-full border-collapse border border-black text-xs text-black text-center">
              <tbody>
                <tr className="font-bold">
                  <td className="border border-black p-1">Course Outcomes</td>
                  <td className="border border-black p-1">CO1</td>
                  <td className="border border-black p-1">CO2</td>
                  <td className="border border-black p-1">CO3</td>
                  <td className="border border-black p-1">CO4</td>
                  <td className="border border-black p-1">CO5</td>
                </tr>
                <tr>
                  <td className="border border-black p-1 font-bold">Percentage</td>
                  <td className="border border-black p-1">{coCoverage.co1}%</td>
                  <td className="border border-black p-1">{coCoverage.co2}%</td>
                  <td className="border border-black p-1">{coCoverage.co3}%</td>
                  <td className="border border-black p-1">{coCoverage.co4}%</td>
                  <td className="border border-black p-1">{coCoverage.co5}%</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="flex-1">
            <h3 className="font-bold text-sm text-black mb-2 text-center">Percentage of Syllabus Coverage</h3>
            <table className="w-full border-collapse border border-black text-xs text-black text-center">
              <tbody>
                <tr className="font-bold">
                  <td className="border border-black p-1">Modules Covered</td>
                  <td className="border border-black p-1">1</td>
                  <td className="border border-black p-1">2</td>
                  <td className="border border-black p-1">3</td>
                  <td className="border border-black p-1">4</td>
                  <td className="border border-black p-1">5</td>
                </tr>
                <tr>
                  <td className="border border-black p-1 font-bold">Percentage</td>
                  <td className="border border-black p-1">{syllabusCoverage.s1}%</td>
                  <td className="border border-black p-1">{syllabusCoverage.s2}%</td>
                  <td className="border border-black p-1">{syllabusCoverage.s3}%</td>
                  <td className="border border-black p-1">{syllabusCoverage.s4}%</td>
                  <td className="border border-black p-1">{syllabusCoverage.s5}%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

      </div>
    </div>
  )
}

/**
 * A textarea that auto-grows to fit its content and renders KaTeX math when not actively editing.
 */
function AutoGrowTextarea({
  value,
  onChange,
}: {
  value: string
  onChange: (v: string) => void
}) {
  const [isEditing, setIsEditing] = useState(false)
  const ref = useRef<HTMLTextAreaElement>(null)

  const resize = () => {
    const el = ref.current
    if (!el) return
    el.style.height = "auto"
    el.style.height = `${el.scrollHeight}px`
  }

  useLayoutEffect(() => {
    if (isEditing) resize()
  }, [value, isEditing])

  if (isEditing) {
    return (
      <textarea
        ref={ref}
        value={value}
        autoFocus
        onBlur={() => setIsEditing(false)}
        onChange={e => {
          onChange(e.target.value)
          resize()
        }}
        rows={1}
        className="w-full bg-blue-50/40 resize-none overflow-hidden focus:outline-none ring-1 ring-blue-400 rounded-sm p-1 leading-snug cursor-text text-sm"
      />
    )
  }

  return (
    <div
      onClick={() => setIsEditing(true)}
      className="w-full cursor-text hover:bg-slate-50/80 rounded p-0.5 leading-snug text-sm print:hover:bg-transparent print:p-0 transition-colors"
      title="Click to edit text"
    >
      <MathText text={value} />
    </div>
  )
}

function normalizeFigureSrc(src: string): string {
  const norm = src.replace(/\\/g, "/")
  const match = norm.match(/\/derived\/([a-fA-F0-9]+)\/figures\/([^/]+)$/)
  if (match) {
    return `/api/figures/${match[1]}/${match[2]}`
  }
  return src
}

function FigureImage({ src, alt }: { src: string; alt: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <div className="px-3 py-2 border border-dashed border-slate-400 text-xs text-slate-600 bg-slate-50 rounded">
        Figure unavailable
      </div>
    )
  }
  return (
    <img
      src={src}
      alt={alt}
      onError={() => setFailed(true)}
      className="max-h-40 border border-black object-contain"
    />
  )
}

function QuestionFigures({ images, qNo }: { images?: string[]; qNo: number }) {
  if (!images || images.length === 0) return null
  const unique = Array.from(new Set(images.map(normalizeFigureSrc)))
  return (
    <div className="flex flex-wrap gap-3 mt-2">
      {unique.map((src, i) => (
        <FigureImage
          key={`${src}-${i}`}
          src={src}
          alt={`Figure ${i + 1} for question ${qNo}`}
        />
      ))}
    </div>
  )
}

/** Lowercase roman numerals for nested part labels (i, ii, iii …). */
function toRoman(n: number): string {
  const map: [number, string][] = [[10, "x"], [9, "ix"], [5, "v"], [4, "iv"], [1, "i"]]
  let out = ""
  let rem = n
  for (const [val, sym] of map) {
    while (rem >= val) {
      out += sym
      rem -= val
    }
  }
  return out
}

/** Fallback single sub-question built from the flattened top-level fields. */
function fallbackSub(q: QuestionWithSubs): SubQuestion {
  return { label: "a", text: q.text, marks: q.marks, co: q.co, rbt: q.rbt, images: q.images }
}

/** Render all table rows for one question block (one <tr> per sub-question). */
function renderQuestionRows(
  q: QuestionWithSubs,
  updateSubText: (qNo: number, subIndex: number, text: string) => void,
): React.ReactNode[] {
  const subs = q.subQuestions && q.subQuestions.length > 0 ? q.subQuestions : [fallbackSub(q)]
  const multi = subs.length > 1
  const subImgSet = new Set(
    subs.flatMap(s => (s.images || []).map(normalizeFigureSrc))
  )
  const extraTopImages = (q.images || [])
    .map(normalizeFigureSrc)
    .filter(src => !subImgSet.has(src))

  return subs.map((sub, i) => (
    <tr key={`${q.qNo}-${i}`} className="print-break-inside-avoid">
      {i === 0 && (
        <td rowSpan={subs.length} className="border border-black p-2 text-center align-top">
          {q.qNo}.
        </td>
      )}
      <td className="border border-black p-2 align-top">
        <div className="flex gap-1.5">
          {multi && <span className="font-medium shrink-0 pt-0.5">{sub.label})</span>}
          <div className="flex-1 min-w-0">
            <AutoGrowTextarea
              value={sub.text}
              onChange={v => updateSubText(q.qNo, i, v)}
            />
            {sub.parts && sub.parts.length > 0 && (
              <div className="mt-1 space-y-0.5">
                {sub.parts.map((part, pi) => (
                  <div key={pi} className="flex gap-2 pl-4">
                    <span className="shrink-0">({toRoman(pi + 1)})</span>
                    <span className="break-words">{part}</span>
                  </div>
                ))}
              </div>
            )}
            <QuestionFigures
              images={i === 0 && extraTopImages.length > 0 ? [...(sub.images || []), ...extraTopImages] : sub.images}
              qNo={q.qNo}
            />
          </div>
        </div>
      </td>
      <td className="border border-black p-2 text-center align-top">{sub.marks}</td>
      <td className="border border-black p-2 text-center align-top">{sub.co}</td>
      <td className="border border-black p-2 text-center align-top">{sub.rbt}</td>
    </tr>
  ))
}

function renderQuestions(
  questions: QuestionWithSubs[],
  updateSubText: (qNo: number, subIndex: number, text: string) => void,
  isSEE: boolean,
) {
  const rows: React.ReactNode[] = []

  // Group by OR pair (Q1 & Q2, Q3 & Q4 …). In SEE each pair is a Module.
  for (let pair = 0; pair < 5; pair++) {
    const q1 = questions.find(q => q.qNo === pair * 2 + 1)
    const q2 = questions.find(q => q.qNo === pair * 2 + 2)

    // SEE: full-width Module header before each pair.
    if (isSEE && (q1 || q2)) {
      rows.push(
        <tr key={`mod-${pair}`} className="print-break-inside-avoid">
          <td colSpan={5} className="border border-black p-1 text-center font-bold bg-gray-100 print:bg-white">
            Module - {pair + 1}
          </td>
        </tr>
      )
    }

    if (q1) rows.push(...renderQuestionRows(q1, updateSubText))

    if (q1 && q2) {
      rows.push(
        <tr key={`or-${pair}`} className="print-break-inside-avoid bg-gray-100/50 print:bg-white">
          <td colSpan={5} className="border border-black p-1 text-center font-bold">OR</td>
        </tr>
      )
    }

    if (q2) rows.push(...renderQuestionRows(q2, updateSubText))

    // Visual gap between pairs (screen only); SEE modules already read as grouped.
    if ((q1 || q2) && pair < 4 && !isSEE) {
      rows.push(
        <tr key={`sep-${pair}`} className="print:hidden">
          <td colSpan={5} className="h-4"></td>
        </tr>
      )
    }
  }

  return rows
}
