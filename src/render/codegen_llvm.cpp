#include "codegen_llvm.hpp"
#include <iomanip>
#include <iostream>
#include <cassert>

// LLVM IR format helper
// https://llvm.org/docs/LangRef.html

// No local emit needed, using Codegen::emit

std::string CodegenLLVM::alloc_label(const std::string& prefix) {
  return prefix + std::to_string(label_counter++);
}

std::string CodegenLLVM::get_val(int id) {
  if (val_map.count(id)) {
    return val_map[id];
  }
  return "%unk";
}

std::string CodegenLLVM::generate(const Linearizer &lin, const std::string &kernel_name) {
  out.str(""); out.clear(); val_map.clear(); loop_stack.clear(); label_counter = 0; indent_level = 0;


  // define void @kernel(float* %buf0, float* %buf1, ...)
  int num_bufs = 0;
  for (const auto& op : lin.iops) if (op->op == Op::DEFINE_GLOBAL) num_bufs++;
  
  out << "define void @" << kernel_name << "(";
  for (int i = 0; i < num_bufs; i++) {
    if (i > 0) out << ", ";
    out << "float* %buf" << i;
  }
  out << ") {\n";
  indent_level++;
  

  emit("entry:");
  

  for (auto &u : lin.iops) {
    std::string res = "%v" + std::to_string(u->id);
    
    switch (u->op) {
      
      case Op::DEFINE_GLOBAL: {
        int idx = std::get<int>(u->arg);
        val_map[u->id] = "%buf" + std::to_string(idx);
        break;
      }
      
      case Op::CONST: {
        if (std::holds_alternative<int>(u->arg)) {
          val_map[u->id] = std::to_string(std::get<int>(u->arg));
        } else {
          float f = std::get<float>(u->arg);
          std::ostringstream ss;
          ss << "0x" << std::hex << std::uppercase << *(uint32_t*)(&f);

          val_map[u->id] = "0x" + ([&](){ 
            uint64_t v; 
            double d = (double)f; 
            std::memcpy(&v, &d, 8); 
            std::ostringstream h; h << std::hex << std::uppercase << v; 
            return h.str(); 
          })();

          std::ostringstream dss; dss << std::scientific << f;
          val_map[u->id] = dss.str();
        }
        break;
      }

      case Op::LOOP: {
        std::string idx_ptr = "%ptr" + std::to_string(u->id);
        emit(idx_ptr + " = alloca i32");
        emit("store i32 0, i32* " + idx_ptr); // i = 0
        
        LoopLabels labels;
        labels.cond = alloc_label("loop_cond");
        labels.body = alloc_label("loop_body");
        labels.end  = alloc_label("loop_end");
        labels.index_ptr_reg = idx_ptr;
        
        emit("br label %" + labels.cond);
        
        indent_level--; emit(labels.cond + ":"); indent_level++;
        std::string curr_i = "%i" + std::to_string(u->id);
        emit(curr_i + " = load i32, i32* " + idx_ptr);
        val_map[u->id] = curr_i; 
        
        int bound = 1;
        if (!u->src.empty()) {
            if (std::holds_alternative<int>(u->src[0]->arg)) bound = std::get<int>(u->src[0]->arg);
            else bound = (int)std::get<float>(u->src[0]->arg);
        }
        std::string cmp = "%cmp" + std::to_string(u->id);
        emit(cmp + " = icmp slt i32 " + curr_i + ", " + std::to_string(bound));
        emit("br i1 " + cmp + ", label %" + labels.body + ", label %" + labels.end);
        
        indent_level--; emit(labels.body + ":"); indent_level++;
        
        loop_stack.push_back(labels);
        break;
      }
      
      case Op::ENDLOOP: {
        auto labels = loop_stack.back();
        loop_stack.pop_back();
        
        std::string tmp_i = "%inc_ld" + std::to_string(u->id);
        std::string next_i = "%inc" + std::to_string(u->id);
        emit(tmp_i + " = load i32, i32* " + labels.index_ptr_reg);
        emit(next_i + " = add nsw i32 " + tmp_i + ", 1");
        emit("store i32 " + next_i + ", i32* " + labels.index_ptr_reg);
        
        emit("br label %" + labels.cond);
        
        indent_level--; emit(labels.end + ":"); indent_level++;
        break;
      }

      case Op::LOAD: {
          std::string base = get_val(u->src[0]->id);
          std::string idx  = get_val(u->src[1]->id); // i32
          std::string ptr  = "%ptr" + std::to_string(u->id);
          emit(ptr + " = getelementptr inbounds float, float* " + base + ", i32 " + idx);
          emit(res + " = load float, float* " + ptr);
          val_map[u->id] = res;
          break;
      }
      
      case Op::STORE: {
          std::string base = get_val(u->src[0]->id);
          std::string idx  = get_val(u->src[1]->id);
          std::string val  = get_val(u->src[2]->id);
          std::string ptr  = "%ptr" + std::to_string(u->id);
          emit(ptr + " = getelementptr inbounds float, float* " + base + ", i32 " + idx);
          emit("store float " + val + ", float* " + ptr);
          break;
      }
      
      case Op::ADD: {
          emit(res + " = fadd float " + get_val(u->src[0]->id) + ", " + get_val(u->src[1]->id));
          val_map[u->id] = res;
          break;
      }
      
      case Op::SUB: {
          emit(res + " = fsub float " + get_val(u->src[0]->id) + ", " + get_val(u->src[1]->id));
          val_map[u->id] = res;
          break;
      }
      
      case Op::MUL: {
          emit(res + " = fmul float " + get_val(u->src[0]->id) + ", " + get_val(u->src[1]->id));
          val_map[u->id] = res;
          break;
      }
      
      case Op::DIV: {
          emit(res + " = fdiv float " + get_val(u->src[0]->id) + ", " + get_val(u->src[1]->id));
          val_map[u->id] = res;
          break;
      }
        
      default: break;
    }
  }
  
  emit("ret void");
  indent_level--;
  out << "}\n";
  
  return out.str();
}
