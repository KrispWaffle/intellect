#include "graph.hpp"
int unique{};
size_t ComputationGraph::size() const
{
    return computation.size();
}

void ComputationGraph::clear()
{
    computation.clear();
}
bool is_ConstValue(IOpPtr x){
    return x->op == Op::CONST;
}
int ComputationGraph::print(const std::shared_ptr<Tensor> &t, int depth)
{

    std::cout << "\r";
    std::string indent(depth * 2, ' ');
    std::cout << indent << "Tensor op=" << static_cast<int>(t->op) << " id=" << t->id << "\n";
    for (auto &s : t->src)
    {
        print(s, depth + 1);
    }
    return 0;
}
std::string op_to_str(Op op)
{
    switch (op)
    {
    case Op::ADD:
        return "ADD";
    case Op::SUB:
        return "SUB";
    case Op::MUL:
        return "MUL";
    case Op::DIV:
        return "DIV";
    case Op::CONST:
        return "CONST";
    case Op::STORE:
        return "STORE";
    case Op::BUFFER:
        return "BUFFER";
    case Op::ARRAY:
        return "ARRAY";
    default:
        return "UNK";
    }
}

std::string dtype_to_str(Dtype dt)
{
    switch (dt)
    {
    case Dtype::FLOAT:
        return "float";

    default:
        return "unk";
    }
}
std::string shape_to_str(std::vector<int> shape){
    if (shape.empty()) return "[]"; 
    if (shape.size() < 2) return "[" + std::to_string(shape[0]) + "]"; 
    
  
    std::string ret{"["};
    ret+= std::to_string(shape[0]) + "," + std::to_string(shape[1]) + "]";
    return ret;
}
std::string hash_node(const IOpPtr &node)
{
    std::ostringstream oss;
    oss << std::to_string(node->id) << "_";
    oss << op_to_str(node->op) << "_";
    oss << dtype_to_str(node->dtype) << "_";
    if (node->op == Op::CONST)
    {
        if (std::holds_alternative<float>(node->arg))
        {
            oss << "f" << std::get<float>(node->arg) << "_";
        }
        else if (std::holds_alternative<int>(node->arg))
        {
            oss << "i" << std::get<int>(node->arg) << "_";
        }
        else if (std::holds_alternative<std::string>(node->arg))
        {
            oss << "s" << std::get<std::string>(node->arg) << "_";
        }
    }
    for (auto &s : node->src)
    {
        oss << "[" << hash_node(s) << "]";
    }
 
    return oss.str();
}

void hash_test(IOpPtr n)
{
    std::string res = hash_node(n);
    std::cout << res << std::endl;
}
// from tensor to IOp
IOpPtr ComputationGraph::lower(const std::shared_ptr<Tensor> &t)
{
    auto it = lowered.find(t->id);
    if (it != lowered.end())
        return it->second;

    auto node = std::make_shared<IOp>();

    node->op = t->op;
    node->dtype = Dtype::FLOAT;
    assert(t->id >= 0);
    node->id = t->id;
    node->shape = t->shape;
    switch (t->op)
    {
    case Op::CONST:

        node->arg = std::get<float>(t->data);
        break;
    case Op::ARRAY:
    {

        if (std::holds_alternative<float *>(t->data))
        {
            auto buffer = std::make_shared<IOp>();
            buffer->op = Op::BUFFER;
            buffer->arg = static_cast<int>(t->numel);
            buffer->shape = {static_cast<int>(t->numel)};
            node->src.push_back(buffer);
            
        }
       
        break;
    }
    }

    for (auto &child : t->src)
    {
        node->src.push_back(lower(child));
    }
    lowered[t->id] = node;
    static std::unordered_map<std::string, IOpPtr> seen;

    std::string key = hash_node(node);
    auto it_seen = seen.find(key);
    if (it_seen != seen.end()){
        lowered[t->id] = it_seen->second;
        return it_seen->second;
    }
        

    seen[key] = node;
    return node;
}
IOpPtr apply_optimizations(IOpPtr root, const std::vector<OptimizationRule> &rules)
{
    std::unordered_map<IOp *, IOpPtr> cache;

    std::function<IOpPtr(IOpPtr)> rewrite = [&](IOpPtr node) -> IOpPtr
    {
        if (!node)
            return nullptr;

        if (auto it = cache.find(node.get()); it != cache.end())
            return it->second;

        std::vector<IOpPtr> new_src;
        for (auto &s : node->src)
        {
            new_src.push_back(rewrite(s));
        }

        auto new_node = std::make_shared<IOp>(*node);
        new_node->src = std::move(new_src);

        for (const auto &rule : rules)
        {
            if (rule.match(new_node))
            {
                auto result = rule.rewrite(new_node);
                cache[node.get()] = result;
                return result;
            }
        }

        cache[node.get()] = new_node;
        return new_node;
    };

    return rewrite(root);
}

OptimizationRule const_fold = {
    "const_fold",
    [](IOpPtr n)
    {
        return n->src.size() == 2 &&
               n->src[0]->op == Op::CONST &&
               n->src[1]->op == Op::CONST &&
               std::holds_alternative<float>(n->src[0]->arg) &&
               std::holds_alternative<float>(n->src[1]->arg);
    },
    [](IOpPtr n)
    {
        float a = std::get<float>(n->src[0]->arg);
        float b = std::get<float>(n->src[1]->arg);
        float res;
        switch (n->op)
        {
        case Op::ADD:
            res = a + b;
            break;
        case Op::MUL:
            res = a * b;
            break;
        case Op::SUB:
            res = a - b;
            break;
        case Op::DIV:
            res = (b != 0) ? a / b : 0;
            break;
        default:
            return n;
        }
        n->src.clear();
        n->dtype = Dtype::FLOAT;
        n->arg = res;
        n->op = Op::CONST;
        return n;
    }};

OptimizationRule mul_zero = {
    "mul_zero",
    [](IOpPtr n)
    {
        return n->op == Op::MUL && n->src.size()>=2;
    },
    [](IOpPtr n)
    {
      
        const IOpPtr a  = n->src[0];
        const IOpPtr b = n->src[1];
        auto is_zero_const = [](IOpPtr x) {
            return x->op == Op::CONST && std::get<float>(x->arg) == 0.0f;
        };

        if (is_zero_const(a) || is_zero_const(b)) {
            n->src.clear();
            n->op = Op::CONST;
            n->dtype = Dtype::FLOAT;
            n->arg = 0.0f;
            return n;
        }
        
        return n;
    }};
OptimizationRule add_zero ={
    "add_zero",
    [](IOpPtr n)
    {
        return n->op == Op::ADD && n->src.size()>=2;
    },
    [](IOpPtr n)
    {
      
        const IOpPtr a  = n->src[0];
        const IOpPtr b = n->src[1];
        auto is_zero_const = [](IOpPtr x) {
            return x->op == Op::CONST && std::get<float>(x->arg) == 0.0f;
        };

        if (is_zero_const(a) ) {
            n->src.clear();
            n = b; 
        }else if(is_zero_const(b)){
            n->src.clear();
            n=a;
        }
        
        return n;
}};
OptimizationRule mul_one ={
    "mul_one",
    [](IOpPtr n)
    {
        return n->op == Op::MUL && n->src.size()>=2;
    },
    [](IOpPtr n)
    {
      
        const IOpPtr a  = n->src[0];
        const IOpPtr b = n->src[1];
        auto is_one_const = [](IOpPtr x) {
            return x->op == Op::CONST && std::get<float>(x->arg) == 1.0f;
        };

        if (is_one_const(a) ) {
            n->src.clear();
            n = b; 
         
        }else if(is_one_const(b)){
            n->src.clear();
            n=a;
        }
        
        return n;
}};
OptimizationRule times_two ={
    "times_two",
    [](IOpPtr n)
    {
        return n->op == Op::MUL && n->src.size()==2;
    },
    [](IOpPtr n)
    {
        const IOpPtr a  = n->src[0];
        const IOpPtr b = n->src[1];
        if (is_ConstValue(a) && std::get<float>(a->arg) == 2.0f ) {
            n->src[0] = b;
            n->op = Op::ADD;
             
         
        }else if(is_ConstValue(b) && std::get<float>(b->arg) == 2.0f){
            n->src[1] = a;
            n->op = Op::ADD;

        }

        

        return n;
}};
OptimizationRule div_one ={
    "div_one",
    [](IOpPtr n)
    {
        return n->op == Op::DIV && n->src.size()==2;
    },
    [](IOpPtr n)
    {
        const IOpPtr a  = n->src[0];
        const IOpPtr b = n->src[1];
        if (is_ConstValue(a) && std::get<float>(a->arg) == 1.0f ) {
            n->src.clear();
            n=b;
             
         
        }else if(is_ConstValue(b) && std::get<float>(b->arg) == 1.0f){
            n->src.clear();
            n=a;
        }

        

        return n;
}};
OptimizationRule self_sub ={
    "self_sub",
    [](IOpPtr n)
    {
        return n->op == Op::SUB && n->src.size()==2;
    },
    [](IOpPtr n)
    {
      
        const IOpPtr a  = n->src[0];
        
        const IOpPtr b = n->src[1];
        if(a->id==b->id){
            n->src.clear();
            n->op = Op::CONST;
            n->dtype = Dtype::FLOAT;
            n->arg = 0.0f;
            return n;
        }

        
        
        return n;
}};
std::vector<OptimizationRule> constant_propagation = {
    const_fold,

};
std::vector<OptimizationRule> algebra = {
    mul_zero,
    add_zero,
    mul_one,
    self_sub,
    times_two,
    div_one,
};
void ComputationGraph::optimize(IOpPtr &root)
{
    root = apply_optimizations(root, constant_propagation);
    root = apply_optimizations(root, algebra);
}
void ComputationGraph::analyze_graph(IOp *node, std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache)
{
    if (cache.find(node) != cache.end())
        return;

    int id = (int)cache.size();
    cache[node] = {id, 0, false};

    for (auto &child : node->src)
    {
        analyze_graph(child.get(), cache);
        std::get<1>(cache[child.get()])++;
    }
}

std::string ComputationGraph::pretty_print(IOp *x, std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache, int d)
{
    auto &entry = cache[x];
    int id = std::get<0>(entry);
    int refcount = std::get<1>(entry);
    bool &printed = std::get<2>(entry);

    if (printed)
        return std::string(d, ' ') + "x" + std::to_string(id);

    printed = true;

    std::string out(d, ' ');
    if (refcount > 1)
        out += "x" + std::to_string(id) + ":=";

    out += "IOp(" + op_to_str(x->op) + ", " + dtype_to_str(x->dtype) + ", " + shape_to_str(x->shape);
    if (std::holds_alternative<float>(x->arg))
        out += ", arg=" + std::to_string(std::get<float>(x->arg));
    else if (std::holds_alternative<std::string>(x->arg))
        out += ", arg=" + std::get<std::string>(x->arg);
    else if (std::holds_alternative<int>(x->arg))
        out += ", arg=" + std::to_string(std::get<int>(x->arg));
    if (!x->src.empty())
    {
        out += ", src=(";
        for (size_t i = 0; i < x->src.size(); i++)
        {
            if (i > 0)
                out += ",";
            out += "\n" + pretty_print(x->src[i].get(), cache, d + 2);
        }
        out += ")";
    }
    out += ")";
    return out;
}

std::string ComputationGraph::pretty_print(IOp *root)
{
    /*
        Cache
        int: Node ID
        int: Ref count
        bool: Printed Flag
    */
    std::unordered_map<IOp *, std::tuple<int, int, bool>> cache;
    analyze_graph(root, cache);
    return pretty_print(root, cache, 0);
}