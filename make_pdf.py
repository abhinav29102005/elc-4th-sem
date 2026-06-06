import os
from fpdf import FPDF

class PresentationPDF(FPDF):
    def header(self):
        # Logo or top border
        self.set_fill_color(0, 102, 204)
        self.rect(0, 0, 297, 15, 'F')
        
        # Header text
        self.set_y(5)
        self.set_font("helvetica", "B", 12)
        self.set_text_color(255, 255, 255)
        self.cell(0, 5, "Emotion-Aware Object Detection - ELC 2025-26", border=0, align="R")
        self.ln(20)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Slide {self.page_no()} - Abhinav Kumar Singh / 1024030440", 0, 0, "C")

def create_presentation():
    # Landscape A4
    pdf = PresentationPDF(orientation='L', unit='mm', format='A4')
    pdf.set_auto_page_break(auto=True, margin=15)
    
    with open("presentation_outline.txt", "r") as f:
        content = f.read()

    slides = content.split("# Slide")
    
    for slide in slides:
        slide = slide.strip()
        if not slide:
            continue
            
        pdf.add_page()
        
        lines = slide.split('\n')
        
        # Title
        title_line = lines[0].strip()
        # Remove '1: ', '2: ' etc if exists
        if ":" in title_line:
            title = title_line.split(":", 1)[1].strip()
        else:
            title = title_line
            
        pdf.set_font("helvetica", "B", 24)
        pdf.set_text_color(0, 51, 102)
        pdf.cell(0, 20, title, new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.ln(10)
        
        # Content
        pdf.set_font("helvetica", "", 16)
        pdf.set_text_color(0, 0, 0)
        
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            
            if line.startswith("-"):
                pdf.set_font("helvetica", "B", 16)
                pdf.cell(10, 10, "-", new_x="RIGHT", new_y="TOP")
                pdf.set_font("helvetica", "", 16)
                pdf.multi_cell(0, 10, line[1:].strip())
                pdf.ln(5)
            else:
                pdf.multi_cell(0, 10, line)
                pdf.ln(5)
                
    pdf.output("Emotion_Aware_Object_Detection_Presentation.pdf")
    print("PDF Presentation successfully created as Emotion_Aware_Object_Detection_Presentation.pdf")

if __name__ == "__main__":
    create_presentation()
