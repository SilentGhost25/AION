export interface PaperConfig {
  institutionDepartment: string;
  subjectName: string;
  subjectCode: string;
  examType: string;
  semester: number;
  batch: string;
  maxMarks: number;
  duration: string;
  dateOfExam: string;
  schemeId?: string;
}

export interface SectionInput {
  sectionNumber: number;
  mainQuestions: number;
  subQuestionsPerQ: number;
  marks: number;
  notesText: string;
}

export interface GeneratedQuestion {
  qNo: number;
  text: string;
  marks: number;
  co: string;
  rbt: string;
  sectionNumber?: number;
  isOrQuestion?: boolean;
  subQuestions?: Array<{
    label: string;
    text: string;
    marks: number;
    co: string;
    rbt: string;
    parts?: string[];
    images?: string[];
  }>;
  images?: string[];
}

export interface GeneratedPaper {
  paper_id?: string;
  paper_status?: string;
  rawPaper?: any;
  config: PaperConfig;
  questions: GeneratedQuestion[];
  courseOutcomes: string[];
  coCoverage: Record<string, number>;
  syllabusCoverage: Record<string, number>;
  qaReport?: any;
}
