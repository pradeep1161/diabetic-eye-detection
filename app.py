from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import tensorflow as tf
import numpy as np
from PIL import Image as PILImage
import cv2
import google.generativeai as genai
from tf_keras_vis.gradcam import Gradcam
from tf_keras_vis.utils.model_modifiers import ReplaceToLinear
from tf_keras_vis.utils.scores import CategoricalScore
import io
import os
import base64
import markdown
from dotenv import load_dotenv
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime

# Load environment variables
load_dotenv()

# Flask app + DB
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "supersecretkey")
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL", "sqlite:///patients.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

# Login manager
login_manager = LoginManager(app)
login_manager.login_view = "login"

# Model storage
models = {}
IMG_SIZE = (224, 224)
FUNDUS_CLASS_NAMES = ['Cataract', 'Diabetic_Retinopathy', 'Glaucoma', 'Normal']
OCT_CLASS_NAMES = ['DME', 'Normal']

# -------------------------
# Database models
# -------------------------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)  # store hashed passwords in production

class DiagnosisRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_name = db.Column(db.String(200))
    age = db.Column(db.Integer)
    diabetes_type = db.Column(db.String(50))
    diabetes_duration = db.Column(db.String(50))
    symptoms = db.Column(db.Text)
    
    # Fundus results
    fundus_disease = db.Column(db.String(120))
    fundus_confidence = db.Column(db.Float)
    fundus_severity = db.Column(db.String(50))
    fundus_image_path = db.Column(db.String(500))
    fundus_heatmap_path = db.Column(db.String(500))
    
    # OCT results
    oct_disease = db.Column(db.String(120))
    oct_confidence = db.Column(db.Float)
    oct_severity = db.Column(db.String(50))
    oct_image_path = db.Column(db.String(500))
    oct_heatmap_path = db.Column(db.String(500))
    
    # Combined diagnosis
    primary_diagnosis = db.Column(db.String(120))
    overall_confidence = db.Column(db.Float)
    overall_severity = db.Column(db.String(50))
    ai_advice = db.Column(db.Text)
    
    timestamp = db.Column(db.DateTime, server_default=db.func.current_timestamp())

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def create_tables():
    with app.app_context():
        db.create_all()

# -------------------------
# Model loading & helpers
# -------------------------
class CastLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.cast(inputs, tf.float32)

def load_all_models():
    print("Loading models... Please wait.")
    try:
        with tf.keras.utils.custom_object_scope({'Cast': CastLayer}):
            models['fundus'] = tf.keras.models.load_model('models/fundus_model.h5', compile=False)
            models['oct'] = tf.keras.models.load_model('models/oct_model.h5', compile=False)
        print("✅ Models loaded successfully!")
    except Exception as e:
        print("❌ Error loading models:", e)

def preprocess_image(image_bytes):
    img = PILImage.open(io.BytesIO(image_bytes)).convert('RGB')
    img_resized = img.resize(IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_array_expanded = np.expand_dims(img_array, axis=0)
    return img_array_expanded, img_array, img_resized  # return expanded array, numpy array, PIL resized image

def generate_gradcam(model, img_array_expanded, img_array_original, class_index):
    try:
        gradcam = Gradcam(model, model_modifier=ReplaceToLinear(), clone=True)
        score = CategoricalScore([class_index])
        cam = gradcam(score, img_array_expanded, penultimate_layer=-1)
        heatmap = np.uint8(cam[0] * 255)
        original_img = np.uint8(img_array_original)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)
        return superimposed_img
    except Exception as e:
        print("Grad-CAM generation failed:", e)
        # fallback: return original as BGR array
        return np.uint8(img_array_original)

def image_pil_to_base64(img_pil):
    buffered = io.BytesIO()
    img_pil.save(buffered, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode()

def array_to_base64(img_array):
    # assume BGR or RGB? we used cv2 operations -> BGR; convert to RGB for PIL
    try:
        img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    except Exception:
        img_rgb = img_array
    img_pil = PILImage.fromarray(img_rgb)
    return image_pil_to_base64(img_pil)

# -------------------------
# Gemini / AI advice
# -------------------------
def get_gemini_advice(disease, severity):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "<p><strong>Error:</strong> API key not set.</p>"

    genai.configure(api_key=api_key)

    # After listing models, suppose you find one named "gemini-2.0-flash"
    model = genai.GenerativeModel('gemini-2.0-flash')  # or whatever valid name

    prompt = f"""
        Act as an expert ophthalmologist. A patient has a potential diagnosis of '{disease}' with '{severity}' severity.

        Provide brief, concise advice in 2-3 short paragraphs (max 150 words total):
        1. Brief explanation of the condition
        2. Key next steps (2-3 bullet points max)
        3. One practical tip for daily care
        
        End with: "This is AI-generated advice. Consult a healthcare professional for proper medical care."
        """

    try:
        response = model.generate_content(prompt)
        return markdown.markdown(response.text)
    except Exception as e:
        return f"<p><strong>AI Advice unavailable.</strong> Error: {e}</p>"

def generate_diagnosis_pdf(patient_data, fundus_result=None, oct_result=None, combined_result=None):
    """Generate a PDF report for diagnosis results"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    
    # Get styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=30,
        alignment=TA_CENTER,
        textColor=colors.darkblue
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=12,
        textColor=colors.darkblue
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6
    )
    
    # Build content
    story = []
    
    # Title
    story.append(Paragraph("AI-DRIVE Diagnosis Report", title_style))
    story.append(Spacer(1, 12))
    
    # Date and time
    current_time = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    story.append(Paragraph(f"Generated on: {current_time}", normal_style))
    story.append(Spacer(1, 20))
    
    # Patient Information
    story.append(Paragraph("Patient Information", heading_style))
    patient_info = [
        ["Patient Name:", patient_data.get('patient_name', 'Not provided')],
        ["Age:", patient_data.get('patient_age', 'Not provided')],
        ["Diabetes Type:", patient_data.get('diabetes_type', 'Not provided')],
        ["Diabetes Duration:", patient_data.get('diabetes_duration', 'Not provided')],
        ["Symptoms:", patient_data.get('symptoms', 'Not provided')]
    ]
    
    patient_table = Table(patient_info, colWidths=[2*inch, 3*inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('BACKGROUND', (1, 0), (1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 20))
    
    # Fundus Results
    if fundus_result and not fundus_result.get('error'):
        story.append(Paragraph("Fundus Analysis Results", heading_style))
        fundus_data = [
            ["Prediction:", fundus_result.get('prediction', 'N/A')],
            ["Confidence:", f"{fundus_result.get('confidence', 'N/A')}%"],
            ["Status/Severity:", fundus_result.get('severity', 'N/A')]
        ]
        
        fundus_table = Table(fundus_data, colWidths=[2*inch, 3*inch])
        fundus_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightblue),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('BACKGROUND', (1, 0), (1, -1), colors.lightcyan),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(fundus_table)
        story.append(Spacer(1, 12))
        
        # AI Advice for Fundus
        if fundus_result.get('ai_advice'):
            story.append(Paragraph("AI Medical Advice", ParagraphStyle('AdviceHeading', parent=styles['Heading3'], fontSize=12, textColor=colors.darkgreen)))
            # Clean HTML tags from AI advice for PDF
            clean_advice = fundus_result['ai_advice'].replace('<p>', '').replace('</p>', '\n').replace('<strong>', '').replace('</strong>', '').replace('<br>', '\n')
            story.append(Paragraph(clean_advice, normal_style))
            story.append(Spacer(1, 15))
    
    # OCT Results
    if oct_result and not oct_result.get('error'):
        story.append(Paragraph("OCT Analysis Results", heading_style))
        oct_data = [
            ["Prediction:", oct_result.get('prediction', 'N/A')],
            ["Confidence:", f"{oct_result.get('confidence', 'N/A')}%"],
            ["Status/Severity:", oct_result.get('severity', 'N/A')]
        ]
        
        oct_table = Table(oct_data, colWidths=[2*inch, 3*inch])
        oct_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgreen),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('BACKGROUND', (1, 0), (1, -1), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(oct_table)
        story.append(Spacer(1, 12))
        
        # AI Advice for OCT
        if oct_result.get('ai_advice'):
            story.append(Paragraph("AI Medical Advice", ParagraphStyle('AdviceHeading', parent=styles['Heading3'], fontSize=12, textColor=colors.darkgreen)))
            # Clean HTML tags from AI advice for PDF
            clean_advice = oct_result['ai_advice'].replace('<p>', '').replace('</p>', '\n').replace('<strong>', '').replace('</strong>', '').replace('<br>', '\n')
            story.append(Paragraph(clean_advice, normal_style))
            story.append(Spacer(1, 15))
    
    # Disclaimer
    story.append(Spacer(1, 20))
    disclaimer = """
    <b>IMPORTANT DISCLAIMER:</b><br/>
    This report is generated by an AI system for preliminary assessment purposes only. 
    It is not a substitute for professional medical diagnosis, treatment, or advice. 
    Always consult with qualified healthcare professionals for proper medical care and diagnosis.
    """
    story.append(Paragraph(disclaimer, ParagraphStyle('Disclaimer', parent=styles['Normal'], fontSize=9, textColor=colors.red, alignment=TA_CENTER)))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer

# -------------------------
# Flask routes
# -------------------------
@app.route('/health')
def health():
    return jsonify({"status": "ok"})
@app.route('/assets/<path:filename>')
def serve_asset(filename):
    return send_from_directory('assets', filename)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/diagnosis')
def diagnosis_page():
    return render_template('diagnosis.html')

@app.route('/dashboard')
@login_required
def dashboard():
    records = DiagnosisRecord.query.order_by(DiagnosisRecord.timestamp.desc()).all()
    
    # Prepare data for charts
    # Disease distribution
    disease_counts = {}
    age_groups = {'0-20': 0, '21-40': 0, '41-60': 0, '61-80': 0, '80+': 0}
    age_disease_data = {}
    
    for record in records:
        # Count diseases
        if record.primary_diagnosis:
            disease = record.primary_diagnosis
            disease_counts[disease] = disease_counts.get(disease, 0) + 1
            
            # Age group analysis
            if record.age:
                if record.age <= 20:
                    age_group = '0-20'
                elif record.age <= 40:
                    age_group = '21-40'
                elif record.age <= 60:
                    age_group = '41-60'
                elif record.age <= 80:
                    age_group = '61-80'
                else:
                    age_group = '80+'
                
                age_groups[age_group] += 1
                
                # Track disease by age group
                if age_group not in age_disease_data:
                    age_disease_data[age_group] = {}
                age_disease_data[age_group][disease] = age_disease_data[age_group].get(disease, 0) + 1
    
    return render_template('dashboard.html', 
                         records=records, 
                         disease_counts=disease_counts,
                         age_groups=age_groups,
                         age_disease_data=age_disease_data)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')
        user = User.query.filter_by(username=username).first()
        if user and user.password == password:
            login_user(user)
            return redirect(url_for('dashboard'))
        return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/predict', methods=['POST'])
def predict():
    # Lazy-load models on first use to speed up startup/port binding
    if not models.get('fundus') or not models.get('oct'):
        load_all_models()
    # Collect patient info
    patient_name = request.form.get('patient_name', '')
    patient_age = request.form.get('patient_age', '')
    diabetes_type = request.form.get('diabetes_type', '')
    diabetes_duration = request.form.get('diabetes_duration', '')
    symptoms = request.form.get('symptoms', '')

    results = {}
    fundus_result = None
    oct_result = None

    # FUNDUS
    if 'fundus_image' in request.files and request.files['fundus_image'].filename != '':
        try:
            fundus_file = request.files['fundus_image']
            bytes_data = fundus_file.read()
            arr_exp, arr_orig, pil_resized = preprocess_image(bytes_data)
            pred = models['fundus'].predict(arr_exp)
            score = tf.nn.softmax(pred[0])
            class_idx = int(np.argmax(score))
            predicted_class = FUNDUS_CLASS_NAMES[class_idx]
            confidence = float(np.max(score) * 100.0)
            severity = "Healthy" if predicted_class == "Normal" else ("Mild" if confidence < 75 else ("Moderate" if confidence < 90 else "High"))
            heatmap_arr = generate_gradcam(models['fundus'], arr_exp, arr_orig, class_idx)

            fundus_result = {
                "original_image": image_pil_to_base64(pil_resized),
                "heatmap_image": array_to_base64(heatmap_arr),
                "prediction": predicted_class,
                "confidence": f"{confidence:.2f}",
                "severity": severity,
                "disease": predicted_class,
                "confidence_value": confidence
            }
            results['fundus_result'] = fundus_result
        except Exception as e:
            print("Fundus predict error:", e)
            results['fundus_result'] = {"error": str(e)}

    # OCT
    if 'oct_image' in request.files and request.files['oct_image'].filename != '':
        try:
            oct_file = request.files['oct_image']
            bytes_data = oct_file.read()
            arr_exp, arr_orig, pil_resized = preprocess_image(bytes_data)
            pred = models['oct'].predict(arr_exp)
            score = tf.nn.softmax(pred[0])
            class_idx = int(np.argmax(score))
            predicted_class = OCT_CLASS_NAMES[class_idx]
            confidence = float(np.max(score) * 100.0)
            severity = "Healthy" if predicted_class == "Normal" else ("Mild" if confidence < 85 else "High")
            heatmap_arr = generate_gradcam(models['oct'], arr_exp, arr_orig, class_idx)

            oct_result = {
                "original_image": image_pil_to_base64(pil_resized),
                "heatmap_image": array_to_base64(heatmap_arr),
                "prediction": predicted_class,
                "confidence": f"{confidence:.2f}",
                "severity": severity,
                "disease": predicted_class,
                "confidence_value": confidence
            }
            results['oct_result'] = oct_result
        except Exception as e:
            print("OCT predict error:", e)
            results['oct_result'] = {"error": str(e)}

    # Determine primary diagnosis and overall severity
    primary_diagnosis = "Normal"
    overall_confidence = 0.0
    overall_severity = "Healthy"
    
    if fundus_result and not fundus_result.get('error'):
        if fundus_result['disease'] != 'Normal':
            primary_diagnosis = fundus_result['disease']
            overall_confidence = fundus_result['confidence_value']
            overall_severity = fundus_result['severity']
    
    if oct_result and not oct_result.get('error'):
        if oct_result['disease'] != 'Normal':
            if primary_diagnosis == "Normal" or oct_result['confidence_value'] > overall_confidence:
                primary_diagnosis = oct_result['disease']
                overall_confidence = oct_result['confidence_value']
                overall_severity = oct_result['severity']

    # Generate AI advice for primary diagnosis
    ai_advice = get_gemini_advice(primary_diagnosis, overall_severity)

    # Add AI advice to individual results if they exist
    if fundus_result and not fundus_result.get('error'):
        fundus_result['ai_advice'] = get_gemini_advice(fundus_result['disease'], fundus_result['severity'])
    
    if oct_result and not oct_result.get('error'):
        oct_result['ai_advice'] = get_gemini_advice(oct_result['disease'], oct_result['severity'])

    # Save combined diagnosis record
    if fundus_result or oct_result:
        rec = DiagnosisRecord(
            patient_name=patient_name or "Unknown",
            age=int(patient_age) if patient_age else None,
            diabetes_type=diabetes_type or '',
            diabetes_duration=diabetes_duration or '',
            symptoms=symptoms or '',
            
            # Fundus results
            fundus_disease=fundus_result['disease'] if fundus_result and not fundus_result.get('error') else None,
            fundus_confidence=fundus_result['confidence_value'] if fundus_result and not fundus_result.get('error') else None,
            fundus_severity=fundus_result['severity'] if fundus_result and not fundus_result.get('error') else None,
            fundus_image_path=fundus_result['original_image'] if fundus_result and not fundus_result.get('error') else None,
            fundus_heatmap_path=fundus_result['heatmap_image'] if fundus_result and not fundus_result.get('error') else None,
            
            # OCT results
            oct_disease=oct_result['disease'] if oct_result and not oct_result.get('error') else None,
            oct_confidence=oct_result['confidence_value'] if oct_result and not oct_result.get('error') else None,
            oct_severity=oct_result['severity'] if oct_result and not oct_result.get('error') else None,
            oct_image_path=oct_result['original_image'] if oct_result and not oct_result.get('error') else None,
            oct_heatmap_path=oct_result['heatmap_image'] if oct_result and not oct_result.get('error') else None,
            
            # Combined diagnosis
            primary_diagnosis=primary_diagnosis,
            overall_confidence=overall_confidence,
            overall_severity=overall_severity,
            ai_advice=ai_advice
        )
        db.session.add(rec)
        db.session.commit()

    # Add combined results to response
    results['combined_result'] = {
        "primary_diagnosis": primary_diagnosis,
        "overall_confidence": f"{overall_confidence:.2f}",
        "overall_severity": overall_severity,
        "ai_advice": ai_advice
    }

    return jsonify(results)

@app.route('/generate_pdf', methods=['POST'])
def generate_pdf():
    """Generate and return a PDF report of the diagnosis results"""
    try:
        # Get the data from the request
        data = request.get_json()
        
        # Extract patient data
        patient_data = {
            'patient_name': data.get('patient_name', 'Not provided'),
            'patient_age': data.get('patient_age', 'Not provided'),
            'diabetes_type': data.get('diabetes_type', 'Not provided'),
            'diabetes_duration': data.get('diabetes_duration', 'Not provided'),
            'symptoms': data.get('symptoms', 'Not provided')
        }
        
        # Extract results
        fundus_result = data.get('fundus_result')
        oct_result = data.get('oct_result')
        combined_result = data.get('combined_result')
        
        # Generate PDF
        pdf_buffer = generate_diagnosis_pdf(patient_data, fundus_result, oct_result, combined_result)
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        patient_name = patient_data['patient_name'].replace(' ', '_') if patient_data['patient_name'] != 'Not provided' else 'Patient'
        filename = f"AI_DRIVE_Diagnosis_Report_{patient_name}_{timestamp}.pdf"
        
        # Return PDF as response
        from flask import Response
        return Response(
            pdf_buffer.getvalue(),
            mimetype='application/pdf',
            headers={
                'Content-Disposition': f'attachment; filename="{filename}"',
                'Content-Type': 'application/pdf'
            }
        )
        
    except Exception as e:
        return jsonify({'error': f'Failed to generate PDF: {str(e)}'}), 500

if __name__ == '__main__':
    create_tables()
    # Defer model loading until first request; avoid debug to prevent reloader issues
    app.run(host='0.0.0.0', port=int(os.getenv("PORT", 8501)), debug=False)
