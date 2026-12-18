import edu.dar.algo.ABACMiner;
import edu.dar.util.*;
import java.io.*;
import java.util.*;

/** I/O-only adaptation of the unmodified TDSC 2015 ACL miner. */
public class BatchAclBridge {
  static void normalizeEmptySets(HashMap<String,HashMap<String,HashSet<String>>> entities,
                                 HashMap<String,Attribute> attributes) {
    for(Map.Entry<String,Attribute> a:attributes.entrySet()) {
      if(a.getValue().getvType()!=ValueType.Set)continue;
      HashSet<HashSet<String>> domain=new HashSet<>();
      for(HashMap<String,HashSet<String>> values:entities.values()) {
        HashSet<String> v=values.get(a.getKey());
        if(v!=null){v.remove("");domain.add(new HashSet<>(v));}
      }
      a.getValue().setSetDomain(domain);
    }
  }
  public static void main(String[] args)throws Exception {
    Parser.parseInputFile(args[0]);
    if(!Parser.config.getRuleList().isEmpty())throw new IllegalArgumentException("policy leakage");
    normalizeEmptySets(Parser.config.getUserAttrInfo(),Parser.config.getUserAttrSet());
    normalizeEmptySets(Parser.config.getResourceAttrInfo(),Parser.config.getResourceAttrSet());
    try(BufferedReader in=new BufferedReader(new FileReader(args[1]))) {
      String line;
      while((line=in.readLine())!=null) {
        String[] p=line.split("\t");String u=p[0],r=p[1],op=p[2];
        Pair<String,String> permission=new Pair<>(op,r);
        Parser.config.getOps().add(op);
        Parser.config.getCoveredUP().add(new Triple<>(u,op,r));
        Parser.config.getUserPerms().computeIfAbsent(u,k->new HashSet<>()).add(permission);
        Parser.config.getPermUsers().computeIfAbsent(permission,k->new HashSet<>()).add(u);
        Parser.config.getUserResources().computeIfAbsent(u,k->new HashSet<>()).add(r);
        Parser.config.getResourceUsers().computeIfAbsent(r,k->new HashSet<>()).add(u);
      }
    }
    long start=System.nanoTime();
    ABACMiner.mineABACPolicy(Parser.config,false,0,false,true,0,0.0,true);
    double seconds=(System.nanoTime()-start)/1e9;
    ResearchFlatExport.write(ABACMiner.resultRules,Parser.config,args[2]+".native.json");
    try(PrintWriter out=new PrintWriter(args[2]+".semantics.json")) {
      List<String> rs=new ArrayList<>();
      for(Rule rule:ABACMiner.resultRules) {
        List<String> triples=new ArrayList<>();
        for(Triple<String,String,String> t:ABACMiner.computeCoveredUPTriple(rule,Parser.config))
          triples.add("["+ResearchFlatExport.quote(t.getFirst())+","+ResearchFlatExport.quote(t.getThird())+","+ResearchFlatExport.quote(t.getSecond())+"]");
        Collections.sort(triples);
        rs.add("{\"wsc\":"+rule.getSize()+",\"text\":"+ResearchFlatExport.quote(rule.toString())+",\"permissions\":["+String.join(",",triples)+"]}");
      }
      out.println("{\"seconds\":"+seconds+",\"rules\":["+String.join(",",rs)+"]}");
    }
  }
}
