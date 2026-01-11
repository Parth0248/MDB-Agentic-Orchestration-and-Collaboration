
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import pandas as pd
import sys
import os
import json
import time

# Add project root to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from latent_agents.database import db
from latent_agents.embeddings import embedding_service
from latent_agents.agents.seed_agents import populate_database

# Lazy imports
def get_memory():
    try:
        from latent_agents.memory import memory, consolidator
        return memory, consolidator
    except ImportError:
        return None, None

def get_planner():
    try:
        from latent_agents.planner import planner
        return planner
    except ImportError:
        return None

def get_optimizer():
    try:
        from latent_agents.adaptation import optimizer
        return optimizer
    except ImportError:
        return None

def get_evaluator():
    try:
        from latent_agents.adaptation import evaluator
        return evaluator
    except ImportError:
        return None

def get_executor():
    try:
        from latent_agents.executor import executor
        return executor
    except ImportError:
        return None

def get_camera_stream():
    try:
        from latent_agents.camera import glasses_stream
        return glasses_stream
    except ImportError:
        return None

# Page Config
st.set_page_config(
    page_title="Latent Agent Swarm",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    div.block-container { padding-top: 2rem; }
    .agent-card { background-color: #1c1e24; border-left: 4px solid #ff4b4b; padding: 0.8rem; margin-bottom: 0.5rem; border-radius: 0.3rem; font-size: 0.9em; }
    .stm-card { border-left-color: #00ff00 !important; }
    .ltm-card { border-left-color: #0088ff !important; }
    .console-text { font-family: 'Courier New', monospace; font-size: 0.85em; color: #aaddff; background: #000; padding: 0.5rem; border-radius: 4px; }
    .metric-value { font-size: 1.5em; font-weight: bold; color: #fff; }
    .metric-label { font-size: 0.8em; color: #aaa; }
</style>
""", unsafe_allow_html=True)

# --- Header & Dynamic State Indicator ---
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.title("🧬 Latent Agent Swarm")
    st.markdown("*Meta-Orchestration Layer | Two-Tier Memory | Gemma Planner*")

with col_head2:
    if st.button("🔄 Reset Ecosystem"):
        populate_database()
        st.success("Reset!")
        st.rerun()

# Dynamic Status Indicator (Replacing Particle Machine)
current_state = st.session_state.get("system_state", "IDLE")

status_colors = {
    "IDLE": "gray",
    "THINKING": "orange",
    "CALLING_AGENTS": "blue",
    "EXECUTING": "green",
    "WAITING_FEEDBACK": "purple"
}
status_color = status_colors.get(current_state, "gray")

st.markdown(f"""
<div style="background-color: #1a1c24; padding: 15px; border-radius: 10px; border: 1px solid #333; display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px;">
    <div style="display: flex; align-items: center; gap: 15px;">
        <div style="width: 15px; height: 15px; background-color: {status_color}; border-radius: 50%; box-shadow: 0 0 10px {status_color};"></div>
        <div style="font-family: monospace; font-size: 1.2em; color: {status_color}; font-weight: bold;">
            SYSTEM STATE: {current_state}
        </div>
    </div>
    <div style="color: #666; font-size: 0.9em;">Gemma (Ollama) | Vector Space: Voyage-3</div>
</div>
""", unsafe_allow_html=True)


# --- Main Dashboard Layout ---
col_left, col_right = st.columns([1.2, 0.8])

mem, consolidator = get_memory()
planner_inst = get_planner()
opt = get_optimizer()

# --- LEFT COLUMN: Dynamic Latent Space ---
with col_left:
    
    # Fetch Agents
    if db.test_connection():
        agents = db.get_all_agents()
        count = len(agents) if agents else 0
        st.subheader(f"🌌 Agent Latent Space (Dynamic) - {count} Agents")
        
        if agents:
            df = pd.DataFrame([{
                "name": a["name"], "role": a["role"], "x": a["coordinates"]["x"],
                "y": a["coordinates"]["y"], "z": a["coordinates"]["z"],
                "cluster": a["cluster_id"],
                "relations": a.get("relations", {})
            } for a in agents])
            
            # --- 1. Lines (Connections) Logic ---
            edge_x = []
            edge_y = []
            edge_z = []
            
            # Draw lines between agents with strong relations Or currently activated sequence
            activated = st.session_state.get("activated_agents", [])
            
            # If we have an active sequence, draw it
            if len(activated) > 1:
                # Get coordinates map
                coord_map = {r["name"]: (r["x"], r["y"], r["z"]) for i, r in df.iterrows()}
                
                for i in range(len(activated) - 1):
                    a1 = activated[i]
                    a2 = activated[i+1]
                    if a1 in coord_map and a2 in coord_map:
                        x0, y0, z0 = coord_map[a1]
                        x1, y1, z1 = coord_map[a2]
                        edge_x.extend([x0, x1, None])
                        edge_y.extend([y0, y1, None])
                        edge_z.extend([z0, z1, None])

            # --- 2. Scatter Plot ---
            # Color by Cluster (Role) usually, but highlight Active
            
            node_colors = []
            node_sizes = []
            
            for name in df["name"]:
                if name in activated:
                    node_colors.append("#00ff00") # Bright Green for Active
                    node_sizes.append(20)
                else:
                    # Default color based on role hash or similar could be better, 
                    # for now simple red/gray distinction
                    node_colors.append("#555555") 
                    node_sizes.append(8)

            fig = go.Figure()

            # Add Edges
            if edge_x:
                fig.add_trace(go.Scatter3d(
                    x=edge_x, y=edge_y, z=edge_z,
                    mode='lines',
                    line=dict(color='#00ff00', width=4),
                    hoverinfo='none'
                ))

            # Add Nodes
            fig.add_trace(go.Scatter3d(
                x=df['x'], y=df['y'], z=df['z'],
                mode='markers+text',
                marker=dict(size=node_sizes, color=node_colors, opacity=0.9),
                text=df['name'], 
                textposition="top center",
                hovertext=df['name'] + "<br>" + df['role']
            ))

            fig.update_layout(
                margin=dict(l=0, r=0, b=0, t=0),
                scene=dict(
                    bgcolor='#0e1117', 
                    xaxis=dict(visible=False), 
                    yaxis=dict(visible=False), 
                    zaxis=dict(visible=False),
                    camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
                ),
                paper_bgcolor='#0e1117', height=450
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # show active agent flow text
            if activated:
                st.info(f"🔗 Execution Flow: {' → '.join(activated)}")

    # Memory Panel
    with st.expander("🧠 Memory System & Recent Context"):
        if mem:
            stats = mem.get_stats()
            c1, c2, c3 = st.columns(3)
            c1.metric("Short-Term Memory", stats["stm"]["total_memories"])
            c2.metric("Long-Term Memory", stats["ltm"]["total_memories"])
            c3.button("Consolidate", on_click=lambda: consolidator.consolidate(summarize=False))
            
            # --- TOP 5 RECENT MEMORIES ---
            st.markdown("**📝 Recent Memories (Last 5):**")
            try:
                recent = mem.stm.get_recent(limit=5)
                if recent:
                    for m in recent:
                        content = m.get("content", "")[:100]
                        # Since we are querying STM specifically, label as STM
                        # Fallback to 'source' field if present, otherwise default to STM
                        mem_source = m.get("source", "stm").upper()
                        mem_type = "STM" if mem_source == "STM" else mem_source
                        
                        st.markdown(f'<div class="agent-card stm-card"><small>[{mem_type}]</small> {content}...</div>', unsafe_allow_html=True)
                else:
                    st.caption("No memories stored yet.")
            except Exception as e:
                st.caption(f"Memory unavailable: {e}")

    # --- CAMERA PANEL ---
    with st.expander("📷 Smart Glasses Feed"):
        camera = get_camera_stream()
        
        if camera:
            # Get current status
            cam_status = camera.get_status()
            
            # Control buttons
            cam_col1, cam_col2, cam_col3 = st.columns(3)
            
            with cam_col1:
                if not cam_status["running"]:
                    if st.button("🔌 Connect Glasses", type="primary"):
                        if camera.start():
                            st.session_state["glasses_connected"] = True
                            st.rerun()
                        else:
                            st.error("Failed to connect. Check COM9.")
                else:
                    if st.button("⏹️ Disconnect"):
                        camera.stop()
                        st.session_state["glasses_connected"] = False
                        st.rerun()
            
            with cam_col2:
                status_color = "🟢" if cam_status["connected"] else "🔴"
                st.markdown(f"{status_color} **{cam_status['port']}**")
            
            with cam_col3:
                st.caption(f"Frames: {cam_status['total_frames']} | Clarity: {cam_status['best_clarity']:.0f}")
            
            # Display latest frame
            if cam_status["running"]:
                frame = camera.get_latest_frame()
                if frame is not None:
                    import cv2
                    # Convert BGR to RGB for Streamlit
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    st.image(frame_rgb, caption="Live Feed") # removing deprecated param, standard image behavior in column is fine, or use use_container_width=True if supported
                else:
                    st.info("Waiting for frames...")
                
                # Show transcripts
                transcripts = camera.get_transcripts(3)
                if transcripts:
                    st.markdown("**🎤 Recent Transcripts:**")
                    for t in transcripts:
                        st.markdown(f'<div class="console-text">{t}</div>', unsafe_allow_html=True)
        else:
            st.warning("Camera module not available. Check pyserial/opencv installation.")


# --- RIGHT COLUMN: Orchestration & Feedback ---
with col_right:
    st.subheader("💬 Mission Control")
    
    # Text flow display
    if "logs" not in st.session_state:
        st.session_state["logs"] = []
        
    chat_container = st.container(height=300)
    for log in st.session_state["logs"]:
        chat_container.text(log)

    user_input = st.text_input("Mission:", placeholder="e.g. 'Audit security logs and notify admin'")
    
    col_btn1, col_btn2 = st.columns(2)
    
    if col_btn1.button("🚀 Execute", type="primary", use_container_width=True):
        if user_input and planner_inst:
            
            # --- PHASE 1: THINKING ---
            st.session_state["system_state"] = "THINKING"
            st.session_state["last_mission"] = user_input  # Store for execution
            st.session_state["logs"].append(f"> Processing: {user_input}")
            st.rerun()

    # --- EXECUTION LOGIC LOOP ---
    state = st.session_state.get("system_state")
    
    if state == "THINKING":
         # Planning
         plan = planner_inst.plan(user_input, include_memory=True)
         st.session_state["last_plan"] = plan
         st.session_state["logs"].append(f"💡 Thought: {plan.get('thought')[:50]}...")
         
         # Move to Calling
         st.session_state["system_state"] = "CALLING_AGENTS"
         st.session_state["activated_agents"] = plan.get("activated_agents", [])
         time.sleep(1.0) # Vis delay
         st.rerun()

    elif state == "CALLING_AGENTS":
        # Visual state to show connections
        st.session_state["logs"].append(f"📞 Activating: {st.session_state['activated_agents']}")
        st.session_state["system_state"] = "EXECUTING"
        time.sleep(0.5)
        st.rerun()
    
    elif state == "EXECUTING":
        # --- ACTUALLY RUN THE AGENTS VIA FIREWORKS ---
        exec_module = get_executor()
        
        if exec_module:
            with st.spinner("⚡ Agents Executing via Fireworks API..."):
                last_plan = st.session_state.get("last_plan", {})
                original_task = st.session_state.get("last_mission", user_input)
                
                # Run the plan
                execution_result = exec_module.execute_plan(last_plan, original_task)
                st.session_state["execution_result"] = execution_result
                
                # Log outputs
                for r in execution_result.get("results", []):
                    if r.get("success"):
                        st.session_state["logs"].append(f"✅ {r.get('agent', 'Unknown')}: Done")
                    elif r.get("status") == "skipped":
                        st.session_state["logs"].append(f"⚠️ Skipped: {r.get('reason')}")
                    else:
                        st.session_state["logs"].append(f"❌ {r.get('agent', 'Unknown')}: Failed")
        
        st.session_state["system_state"] = "WAITING_FEEDBACK"
        st.rerun()

    # --- FEEDBACK PHASE (Adaptation) ---
    if state == "WAITING_FEEDBACK":
        st.success("✅ Execution Complete")
        
        # --- DISPLAY AGENT OUTPUTS ---
        exec_result = st.session_state.get("execution_result", {})
        if exec_result.get("results"):
            with st.expander("📤 Agent Outputs (Click to see each agent's response)", expanded=True):
                for r in exec_result.get("results", []):
                    agent_name = r.get("agent", "Unknown")
                    output = r.get("output", "No output")
                    success = r.get("success", False)
                    
                    status_icon = "✅" if success else "❌"
                    st.markdown(f"**{status_icon} {agent_name}**")
                    st.markdown(f'<div class="console-text">{output[:500]}{"..." if len(output) > 500 else ""}</div>', unsafe_allow_html=True)
                    st.markdown("---")
        
        # --- RLAIF: AI Critique ---
        eval_module = get_evaluator()
        if eval_module and "last_critique" not in st.session_state:
            with st.spinner("🤖 Generating Reflexion Critique..."):
                last_plan = st.session_state.get("last_plan", {})
                critique = eval_module.evaluator.evaluate(
                    task=user_input, # This might be stale if user typed new stuff, but strictly it's the last executed one
                    plan=last_plan,
                    success=True # Assume success for self-reflection unless flagged
                )
                st.session_state["last_critique"] = critique
                
        if "last_critique" in st.session_state:
            c = st.session_state["last_critique"]
            with st.expander("🤖 AI Reflexion (Constitutional Critique)", expanded=True):
                st.write(f"**Analysis**: {c.get('critique')}")
                st.write(f"**Score**: {c.get('score')} / 1.0")
                if c.get("suggestions"):
                    st.write("**Suggestions**:")
                    for s in c.get("suggestions"):
                        st.markdown(f"- {s}")

        st.write("### 📢 Human Feedback")
        st.write("Does this match your intent? Your vote trains the specialized connections.")
        
        fb_col1, fb_col2 = st.columns(2)
        if fb_col1.button("👍 Good", type="primary", use_container_width=True):
            if opt:
                res = opt.process_feedback(st.session_state["last_plan"], success=True, user_rating=1.0)
                st.toast(f"Swarm Adapted! Updated {res['relations_updated']} relations.")
            st.session_state["system_state"] = "IDLE"
            if "last_critique" in st.session_state: del st.session_state["last_critique"]
            st.rerun()
            
        if fb_col2.button("👎 Bad", use_container_width=True):
            if opt:
                opt.process_feedback(st.session_state["last_plan"], success=False, user_rating=0.0)
                st.toast("Swarm Adjusted (Negative Feedback).")
            st.session_state["system_state"] = "IDLE"
            if "last_critique" in st.session_state: del st.session_state["last_critique"]
            st.rerun()


    
    # Display Plan Details
    if "last_plan" in st.session_state:
        with st.expander("📋 Last Plan Details"):
            st.json(st.session_state["last_plan"])
